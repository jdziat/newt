#include "ggml-kiln.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "kiln-kernels.hpp"

#include <kiln/codeobj.h>
#include <kiln/gpu.h>
#include <kiln/hetero.h>
#include <kiln/npu.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace {

static constexpr uint32_t KILN_HW_IP_GFX = 0u;
static constexpr uint32_t KILN_WAIT_TIMEOUT_MS = 10000u;

struct kiln_kernel_table {
    int mul_mat_f32  = -1;
    int mul_mat_f16  = -1;
    int mul_mat_bf16 = -1;
    int mul_mat_q8_0 = -1;
    int mul_mat_q4_0 = -1;
    int bin_2d_f32      = -1;
    int bin_2d_vec4_f32 = -1;
    int add_mul_sig_f32 = -1;
    int scale_f32         = -1;
    int scale_strided_f32 = -1;
    int unary_f32         = -1;
    int glu_2d_f32   = -1;
    int rms_norm_f32       = -1;
    int layer_norm_f32     = -1;
    int rms_norm_fused_f32 = -1;
    int soft_max_f32       = -1;
    int cpy_2d       = -1;
    int get_rows     = -1;
    int set_rows     = -1;

    int mul_mat_vec4_f32     = -1;
    int mul_mat_vec4_f16     = -1;
    int mul_mat_vec4_bf16    = -1;
    int mul_mat_vec4_q8_0    = -1;
    int mul_mat_vec4_q4_0    = -1;
    int mul_mat_vec4_mxfp4   = -1;
    int mul_mat_vec4_q4_K    = -1;
    int mul_mat_vec4_q6_K    = -1;

    int mul_mat_id_vec4_f32  = -1;
    int mul_mat_id_vec4_f16  = -1;
    int mul_mat_id_vec4_bf16 = -1;
    int mul_mat_id_vec4_q8_0 = -1;
    int mul_mat_id_vec4_q8_0_se = -1;
    int mul_mat_id_vec4_q4_0 = -1;
    int mul_mat_id_vec4_mxfp4 = -1;
    int mul_mat_id_vec4_q4_K = -1;
    int mul_mat_id_vec4_q6_K = -1;

    int mul_mat_tile64_f32   = -1;
    int mul_mat_tile64_f16   = -1;
    int mul_mat_tile64_bf16  = -1;
    int mul_mat_tile64_q8_0  = -1;

    int mul_mat_w32_f32      = -1;
    int mul_mat_w32_q8_0     = -1;
    int mul_mat_w32_r8_q8_0  = -1;
    int mul_mat_w32_q4_K     = -1;
    int mul_mat_w32_q4_K_r2  = -1;
    int quantize_f32_to_q8_1_fast = -1;
    int mul_mat_w32_q4_K_q8_r2    = -1;
    int mul_mat_qkv3_q4_K_q8_r2   = -1;
    int mul_mat_glu_q4_K_q8       = -1;
    int mul_mat_vec1_q4_K_q8      = -1;
    int mul_mat_id_w32_q4_K_q8_bias_se_r2 = -1;
    int mul_mat_id_glu_q8out_q4_K_bias_se = -1;
    int mul_mat_id_w32_q4_K_q8_k512_r4    = -1;
    int mul_mat_w32_q4_K_q8_r2_w1         = -1;
    int mul_mat_w32_q8_0_q8_r2_w1         = -1;
    int mul_mat_w32_q4_K_k512_r4_lds      = -1;
    int mul_mat_id_glu_w32_q4_K_q8_bias_se_r2 = -1;
    int mul_mat_id_w32_q4_K_k512_r8_lds       = -1;
    int hc_up_gate_mean_q4_K_q8   = -1;
    int mul_mat_qkv3_q4_K_r2 = -1;
    int mul_mat_glu_q4_K     = -1;
    int mul_mat_vec1_q4_K    = -1;
    int hc_up_gate_mean_q4_K = -1;
    int mul_mat_w32_q5_K     = -1;
    int mul_mat_w32_q6_K     = -1;
    int mul_mat_w32_q6_K_1w  = -1;
    int mul_mat_w32_q6_K_r2  = -1;
    int mul_mat_w32_q6_K_m8  = -1;
    int mul_mat_w32_q6_K_r2_m5 = -1;
    int mul_mat_w32_q6_K_r2_m3 = -1;
    int mul_mat_w32_q6_K_r4_m3 = -1;
    int mul_mat_w32_q6_K_r4_m4 = -1;
    int mul_mat_w32_q8_0_m8  = -1;
    int mul_mat_w32_q8_0_r2_m5 = -1;
    int mul_mat_w32_q8_0_r2_m3 = -1;
    int mul_mat_small_k_f32  = -1;
    int mul_mat_small_kn_f32 = -1;
    int mul_mat_id_w32_q8_0  = -1;
    int mul_mat_id_w32_q4_K  = -1;
    int mul_mat_id_w32_q4_K_r2 = -1;
    int mul_mat_id_w32_q4_K_bias_se = -1;
    int mul_mat_id_w32_q4_K_bias_se_r2 = -1;
    int mul_mat_id_t8_q4_K_bias_se = -1;
    int mul_mat_id_t8_q4_K_bias_se_r2_m5 = -1;
    int mul_mat_id_t8_q4_K_bias_se_r4_m4 = -1;
    int mul_mat_id_glu_t8_q4_K_bias_se_m5 = -1;
    int mul_mat_id_glu_w32_q4_K = -1;

    int mul_mat_wmma_f32     = -1;
    int mul_mat_wmma_f16     = -1;
    int mul_mat_wmma_bf16    = -1;
    int mul_mat_wmma_q8_0    = -1;
    int mul_mat_wmma_q4_K    = -1;
    int mul_mat_wmma_q6_K    = -1;
    int mul_mat_wmma_f16_m16 = -1;
    int mul_mat_wmma_bf16_m16 = -1;
    int mul_mat_wmma_q8_0_m16 = -1;

    int mul_mat_glu_f32      = -1;
    int mul_mat_glu_q8_0     = -1;
    int mul_mat_glu_q6_K     = -1;
    int mul_mat_glu_q6_K_m5  = -1;
    int mul_mat_glu_q6_K_m3  = -1;
    int mul_mat_id_glu_q8_0  = -1;
    int mul_mat_id_wsum_q8_0 = -1;
    int mul_mat_vec1_q8_0    = -1;
    int mul_mat_vec1_q8_0_m5 = -1;
    int mul_mat_vec1_f32     = -1;
    int mul_mat_vec1_bf16    = -1;
    int mul_mat_qkv3_q6_K_r2 = -1;
    int mul_mat_qkv3_q6_K_r2_m5 = -1;
    int mul_mat_qkv3_q6_K_r2_m3 = -1;
    int mul_mat_qkv3_q6_K_r4_m3 = -1;
    int mul_mat_qkv3_q6_K_r4_m4 = -1;
    int mul_mat_id_t8_q8_0   = -1;
    int mul_mat_id_t8_bf16   = -1;
    int mul_mat_id_t8_f16    = -1;
    int mul_mat_w32_r1_bf16  = -1;
    int mul_mat_w32_r4_bf16  = -1;
    int mul_mat_w32_bf16_r16 = -1;
    int mul_mat_w32_r1_f16   = -1;
    int mul_mat_w32_r4_f16   = -1;
    int mul_mat_w32_f16_r16  = -1;
    int mul_mat_id_w32_r4_bf16 = -1;
    int mul_mat_id_w32_r4_f16  = -1;
    int mul_mat_id_wmma_bf16 = -1;
    int mul_mat_id_wmma_f16  = -1;
    int mul_mat_id_wmma_q8_0 = -1;
    int mul_mat_id_wmma_q8_0_t32 = -1;
    int mul_mat_id_w32_mxfp4 = -1;
    int mul_mat_id_wmma_mxfp4_t32 = -1;
    int mul_mat_id_wmma_q4_K_t32 = -1;
    int quantize_f32_to_q8_pq128 = -1;
    int fwht128_f32_to_f32       = -1;
    int mul_mat_w32_pq4_1_q8_r2  = -1;
    int mul_mat_w32_pq4_1_q8_r2_w1 = -1;
    int mul_mat_qkv3_pq4_1_q8_r2 = -1;
    int mul_mat_glu_pq4_1_q8     = -1;
    int mul_mat_vec1_pq4_1_q8    = -1;
    int hc_up_gate_mean_pq4_1_q8 = -1;
    int hc_up_gate_mean_pq4_1_q8_q8out = -1;
    int mul_mat_w32_pq4_1_k512_r4_lds = -1;
    int mul_mat_id_glu_w32_pq4_1_q8_bias_se_r2 = -1;
    int mul_mat_id_w32_pq4_1_k512_r8_lds       = -1;
    int mul_mat_id_w32_pq4_1_q8_r2             = -1;
    int mul_mat_wmma_pq4_1                     = -1;
    int mul_mat_id_wmma_pq4_1_t32              = -1;

    int rope_f32             = -1;
    int gdn_gate_f32         = -1;
    int diag_mask_inf_f32    = -1;
    int l2_norm_f32          = -1;
    int sum_rows_f32         = -1;
    int argmax_f32           = -1;
    int clamp_f32            = -1;
    int ssm_conv_f32         = -1;
    int ssm_conv_tile16_f32  = -1;
    int repeat_2d            = -1;
    int pad_2d_f32           = -1;
    int add_id_f32           = -1;
    int dsv4_moe_wsum_f32    = -1;
    int fill_f32             = -1;
    int fill_b16             = -1;
    int arange_f32           = -1;
    int dsv4_hc_pre_f32      = -1;
    int dsv4_hc_post_f32     = -1;
    int lightning_indexer_f32 = -1;
    int top_k_mask_scatter   = -1;
    int cumsum_f32           = -1;
    int tri_f32              = -1;
    int diag_f32             = -1;
    int solve_tri_f32        = -1;
    int argsort_f32          = -1;
    int kda_conv_f32         = -1;
    int kda_step_f32         = -1;
    int kda_step_reg128_f32  = -1;
    int kda_step_reg128_f16s = -1;
    int gated_delta_net_f32  = -1;
    int topk_moe_f32         = -1;
    int hc_combine_f32       = -1;
    int hc_combine_rms_norm_f32 = -1;
    int hc_combine_rms_norm_1wg_f32 = -1;
    int dsv4_moe_wsum_add_mul_sig_f32 = -1;
    int moe_wsum_shexp_hc_combine_rms_norm_f32 = -1;
    int rms_norm_mul_sig_d128_f32 = -1;
    int hc_gate_mean_f32     = -1;
    int hc_up_gate_mean_q8_0 = -1;
    int hc_up_gate_mean_q8_0_m3 = -1;
    int hc_up_gate_mean_q8_0_m4 = -1;
    int flash_attn_ext_f32   = -1;
    int flash_attn_w32_d128  = -1;
    int flash_attn_w32_d256  = -1;
    int flash_attn_splitk_d256   = -1;
    int flash_attn_splitk_reduce = -1;
    int qtip_mul_mat_r4      = -1;
    int qtip_mul_mat_r2      = -1;
    int qtip_mul_mat_r4_t8   = -1;
    int qtip_mul_mat_r2_t8   = -1;
    int qtip_mul_mat_r4_id_t8 = -1;
    int qtip_mul_mat_r2_id_t8 = -1;
    int qtip_mul_mat_r2_id_wmma = -1;
    int qtip_mul_mat_r2_wmma_m64 = -1;
    int flute_lut_mul_mat    = -1;
    int flute_lut_mul_mat_t8 = -1;
    int flute_lut_mul_mat_id_t8 = -1;
    int flute_lut_mul_mat_id_wmma = -1;
    int flute_lut_mul_mat_wmma_m64 = -1;
    int svdquant_l2_f32      = -1;
    int sparse_csr_mul_mat   = -1;
    int super_expert_route   = -1;
    int super_expert_blend_f32 = -1;
    int zaya_res_scale_f32   = -1;
    int moe_plan_t8          = -1;
    int moe_plan_t16         = -1;
    int moe_plan_t32         = -1;
    int bitcos_mul_mat_f32   = -1;
    int bitcos_mul_mat_id_t8 = -1;
    int bitcos_mul_mat_id_wmma = -1;
    int l2_clip_f32          = -1;
    int concat_2d_b32        = -1;
    int msg_gate_f32         = -1;
    int add_scale_f32        = -1;
    int cpy_transpose_f32    = -1;
    int zaya_router_mlp_topk1_d256 = -1;
    int zaya_cca_v_bs1_f32         = -1;
    int zaya_cca_qk_bs1_hd128      = -1;
    int zaya_svdquant_l2_se_f32    = -1;
    int zaya_flute_se_gu_bs1       = -1;
    int zaya_flute_se_dr_bs1       = -1;
    int zaya_router_fc1_bs1        = -1;
    int zaya_router_fc2_bs1        = -1;
    int zaya_router_out_topk1_bs1  = -1;
    int mul_mat_qkv4_q8_0          = -1;
    int mul_mat_qkv4_q6_K          = -1;
    int zaya_gate_down_eda_f32     = -1;
    int zaya_res_scale_rms_norm_f32 = -1;
    int inkling_sconv_bs1_f32      = -1;
};

struct kiln_va_range {
    uint64_t lo;
    uint64_t hi;
};

struct kiln_device_state {
    std::mutex mutex;
    bool initialized  = false;
    bool available    = false;
    bool has_npu      = false;
    bool is_igpu      = true;
    bool is_gfx12     = false;
    bool pending_async = false;
    bool shader_glc_coherent = false;
    bool graph_first_dispatch = false;
    bool gl1_dirty = false;
    int  cur_barrier   = 1;
    bool cur_issued_barrier = false;
    uint64_t prof_launches = 0;
    uint64_t prof_barriers = 0;
    uint64_t prof_graphs   = 0;
    uint64_t prof_graph_replays = 0;
    uint64_t prof_cpu_enq_ns    = 0;
    uint64_t prof_gpu_wait_ns   = 0;
    uint64_t prof_get_ns        = 0;
    uint64_t prof_get_calls     = 0;
    uint64_t prof_get_bytes     = 0;
    uint64_t prof_set_ns        = 0;
    uint64_t prof_set_calls     = 0;
    uint64_t prof_set_bytes     = 0;
    std::array<uint64_t, GGML_OP_COUNT> prof_op_nodes{};
    std::array<uint64_t, GGML_OP_COUNT> prof_op_launches{};
    std::array<uint64_t, GGML_OP_COUNT> prof_op_barriers{};
    std::array<uint64_t, GGML_OP_COUNT> prof_op_ns{};
    std::vector<std::string> prof_k_names;
    std::vector<uint64_t>    prof_k_calls;
    std::vector<uint64_t>    prof_k_barriers;
    std::vector<uint64_t>    prof_k_ns;
    std::vector<kiln_va_range> dirty_ranges;
    std::vector<kiln_va_range> read_ranges;

    struct captured_graph_entry {
        uint64_t          hash = 0;
        uint64_t          hash2 = 0;
        int               n_nodes = 0;
        kiln_gpu_graph * graph = nullptr;
        uint64_t          last_use = 0;
    };
    static constexpr int MAX_CAPTURED_GRAPHS = 128;
    captured_graph_entry captured_graphs[MAX_CAPTURED_GRAPHS] = {};
    uint64_t             captured_graph_tick = 0;
    uint64_t             buf_alloc_gen = 0;

    kiln_hetero *          hetero   = nullptr;
    kiln_gpu *             gpu      = nullptr;
    kiln_npu *             npu      = nullptr;
    kiln_gpu_code_object * code_obj = nullptr;
    kiln_kernel_table      kernels  = {};
    kiln_gpu_buffer *      svdq_z_bo = nullptr;
    size_t                   svdq_z_sz = 0;
    kiln_gpu_buffer *      fa_split_bo = nullptr;
    size_t                   fa_split_sz = 0;
    kiln_gpu_buffer *      readback_bo = nullptr;
    void *                   readback_map = nullptr;
    size_t                   readback_sz = 0;
    struct moe_plan_slot {
        kiln_gpu_buffer * bo = nullptr;
        size_t   sz        = 0;
        uint64_t ids_va    = 0;
        uint32_t n_used    = 0;
        uint32_t n_tok     = 0;
        uint32_t n_expert  = 0;
        uint32_t max_tasks = 0;
        uint32_t batch_sz  = 0;
    };
    moe_plan_slot moe_plan[4] = {};
    int           moe_plan_lru = 0;
    struct q8_1_slot {
        kiln_gpu_buffer * bo = nullptr;
        size_t   sz        = 0;
        uint64_t x_va      = 0;
        uint64_t x_bytes   = 0;
        uint32_t K         = 0;
        uint32_t n_rows    = 0;
        uint32_t x_stride  = 0;
        uint32_t q8_stride = 0;
    };
    q8_1_slot q8_1_cache[16] = {};
    int       q8_1_lru = 0;
    q8_1_slot q8_pq_cache[16] = {};
    int       q8_pq_lru = 0;
    bool      prefer_q8_pq = false;
    kiln_gpu_buffer * moe_y_scratch_bo = nullptr;
    q8_1_slot fwht_f32_cache[4] = {};
    int       fwht_f32_lru = 0;

    struct kiln_gpu_identity gpu_id  = {};
    struct kiln_npu_info     npu_id  = {};
    std::string                target_name;
    std::string                dev_name = "KILN0";
    std::string                dev_desc;

    ~kiln_device_state() {
        if (gpu && pending_async) {
            (void) kiln_gpu_wait_idle(gpu, KILN_WAIT_TIMEOUT_MS);
            pending_async = false;
        }
        if ((std::getenv("GGML_KILN_STATS") != nullptr || std::getenv("GGML_KILN_PROFILE") != nullptr || std::getenv("GGML_KILN_KPROFILE") != nullptr) && prof_graphs > 0) {
            std::fprintf(stderr, "KILN_STATS: graphs=%llu replays=%llu total_launches=%llu (%.1f/graph) total_barriers=%llu (%.1f/graph) cpu_enq=%.2f ms (%.1f us/g) gpu_wait=%.2f ms (%.1f us/g) get=%.2f ms (%llu calls, %.2f MB) set=%.2f ms (%llu calls, %.2f MB)\n",
                          (unsigned long long)prof_graphs,
                          (unsigned long long)prof_graph_replays,
                          (unsigned long long)prof_launches,
                          (double)prof_launches / (double)prof_graphs,
                          (unsigned long long)prof_barriers,
                          (double)prof_barriers / (double)prof_graphs,
                          (double)prof_cpu_enq_ns / 1e6,
                          (double)prof_cpu_enq_ns / 1e3 / (double)prof_graphs,
                          (double)prof_gpu_wait_ns / 1e6,
                          (double)prof_gpu_wait_ns / 1e3 / (double)prof_graphs,
                          (double)prof_get_ns / 1e6,
                          (unsigned long long)prof_get_calls,
                          (double)prof_get_bytes / 1e6,
                          (double)prof_set_ns / 1e6,
                          (unsigned long long)prof_set_calls,
                          (double)prof_set_bytes / 1e6);
            std::vector<int> ops;
            for (int o = 0; o < GGML_OP_COUNT; ++o) {
                if (prof_op_nodes[o] > 0) ops.push_back(o);
            }
            const bool by_time = (std::getenv("GGML_KILN_PROFILE") != nullptr);
            std::sort(ops.begin(), ops.end(), [&](int a, int b) {
                return by_time ? (prof_op_ns[a] > prof_op_ns[b]) : (prof_op_launches[a] > prof_op_launches[b]);
            });
            for (int o : ops) {
                std::fprintf(stderr, "  %-22s nodes=%6llu (%.1f/g) launches=%6llu (%.1f/g) barriers=%6llu (%.1f/g) time=%8.2f ms (%.1f us/g)\n",
                              ggml_op_name(static_cast<enum ggml_op>(o)),
                              (unsigned long long)prof_op_nodes[o], (double)prof_op_nodes[o] / (double)prof_graphs,
                              (unsigned long long)prof_op_launches[o], (double)prof_op_launches[o] / (double)prof_graphs,
                              (unsigned long long)prof_op_barriers[o], (double)prof_op_barriers[o] / (double)prof_graphs,
                              (double)prof_op_ns[o] / 1e6,
                              (double)prof_op_ns[o] / 1e3 / (double)prof_graphs);
            }
            if (std::getenv("GGML_KILN_KPROFILE") != nullptr) {
                std::vector<size_t> kids;
                for (size_t k = 0; k < prof_k_calls.size(); ++k) {
                    if (prof_k_calls[k] > 0) kids.push_back(k);
                }
                std::sort(kids.begin(), kids.end(), [&](size_t a, size_t b) {
                    return prof_k_ns[a] > prof_k_ns[b];
                });
                std::fprintf(stderr, "KILN_KPROFILE (sorted by total GPU time, %.0f graphs):\n", (double)prof_graphs);
                for (size_t k : kids) {
                    const char * nm = (k < prof_k_names.size() && !prof_k_names[k].empty()) ? prof_k_names[k].c_str() : "?";
                    std::fprintf(stderr, "  %-34s calls=%6llu (%.1f/g) bar=%6llu time=%8.2f ms (%.1f us/g, %.1f us/call)\n",
                                  nm,
                                  (unsigned long long)prof_k_calls[k], (double)prof_k_calls[k] / (double)prof_graphs,
                                  (unsigned long long)prof_k_barriers[k],
                                  (double)prof_k_ns[k] / 1e6,
                                  (double)prof_k_ns[k] / 1e3 / (double)prof_graphs,
                                  (double)prof_k_ns[k] / 1e3 / (double)prof_k_calls[k]);
                }
            }
        }
        for (int g = 0; g < MAX_CAPTURED_GRAPHS; ++g) {
            if (captured_graphs[g].graph) {
                kiln_gpu_graph_destroy(captured_graphs[g].graph);
                captured_graphs[g].graph = nullptr;
            }
            captured_graphs[g].n_nodes = 0;
            captured_graphs[g].hash = 0;
            captured_graphs[g].hash2 = 0;
        }
        if (code_obj) {
            kiln_gpu_code_object_free(code_obj);
            code_obj = nullptr;
        }
        if (svdq_z_bo) {
            kiln_gpu_buffer_free(svdq_z_bo);
            svdq_z_bo = nullptr;
            svdq_z_sz = 0;
        }
        if (fa_split_bo) {
            kiln_gpu_buffer_free(fa_split_bo);
            fa_split_bo = nullptr;
            fa_split_sz = 0;
        }
        if (readback_bo) {
            kiln_gpu_buffer_free(readback_bo);
            readback_bo = nullptr;
            readback_map = nullptr;
            readback_sz = 0;
        }
        for (int s = 0; s < 4; ++s) {
            if (moe_plan[s].bo) {
                kiln_gpu_buffer_free(moe_plan[s].bo);
                moe_plan[s].bo = nullptr;
                moe_plan[s].sz = 0;
            }
        }
        for (int s = 0; s < 16; ++s) {
            if (q8_1_cache[s].bo) {
                kiln_gpu_buffer_free(q8_1_cache[s].bo);
                q8_1_cache[s].bo = nullptr;
                q8_1_cache[s].sz = 0;
            }
        }
        for (int s = 0; s < 16; ++s) {
            if (q8_pq_cache[s].bo) {
                kiln_gpu_buffer_free(q8_pq_cache[s].bo);
                q8_pq_cache[s].bo = nullptr;
                q8_pq_cache[s].sz = 0;
            }
        }
        if (moe_y_scratch_bo) { kiln_gpu_buffer_free(moe_y_scratch_bo); moe_y_scratch_bo = nullptr; }
        for (int s = 0; s < 4; ++s) {
            if (fwht_f32_cache[s].bo) {
                kiln_gpu_buffer_free(fwht_f32_cache[s].bo);
                fwht_f32_cache[s].bo = nullptr;
                fwht_f32_cache[s].sz = 0;
            }
        }
        if (hetero) {
            kiln_hetero_close(hetero);
            hetero = nullptr;
            gpu = nullptr;
            npu = nullptr;
        }
    }
};

struct kiln_buffer_context {
    kiln_device_state *  state     = nullptr;
    kiln_hetero_buffer * hbuf      = nullptr;
    void *                 host_base = nullptr;
    kiln_gpu_buffer *    gpu_bo    = nullptr;
    uint64_t               gpu_va    = 0;
    uint64_t               npu_va    = 0;
    size_t                 alloc_sz  = 0;
    bool                   shared    = false;
};

struct kiln_backend_context {
    kiln_device_state * state = nullptr;
    int                   device = 0;
    std::string           name;
};

// Detect GFX target string (e.g. "gfx1151") without opening /dev/kfd early.
static std::string detect_gfx_target(kiln_gpu * gpu) {
    if (const char * env = std::getenv("GGML_KILN_TARGET"); env && env[0]) {
        if (kiln_co_target_mach(env) >= 0) {
            return env;
        }
        GGML_LOG_WARN("KILN: ignoring unknown GGML_KILN_TARGET='%s'\n", env);
    }

    // Probe KFD sysfs topology for the exact gfx_target_version (e.g. 110501 -> gfx1151).
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path topo_dir("/sys/class/kfd/kfd/topology/nodes");
    if (fs::exists(topo_dir, ec)) {
        for (const auto & entry : fs::directory_iterator(topo_dir, ec)) {
            std::ifstream props(entry.path() / "properties");
            if (!props) {
                continue;
            }
            std::string key;
            uint64_t val = 0;
            uint32_t gfx_ver = 0;
            while (props >> key >> val) {
                if (key == "gfx_target_version" && val > 0) {
                    gfx_ver = static_cast<uint32_t>(val);
                    break;
                }
            }
            if (gfx_ver >= 110000u && gfx_ver < 130000u) {
                const uint32_t major = gfx_ver / 10000u;
                const uint32_t minor = (gfx_ver / 100u) % 100u;
                const uint32_t step  = gfx_ver % 100u;
                char buf[32];
                std::snprintf(buf, sizeof(buf), "gfx%u%x%x", major, minor, step);
                if (kiln_co_target_mach(buf) >= 0) {
                    return buf;
                }
            }
        }
    }

    struct kiln_gpu_ip_info ip = {};
    if (kiln_gpu_ip_info(gpu, KILN_HW_IP_GFX, 0, &ip) == 0) {
        if (ip.major == 12u) {
            return "gfx1201";
        }
        if (ip.major == 11u) {
            if (ip.minor == 5u) {
                return "gfx1151";
            }
            return "gfx1100";
        }
    }
    return "gfx1151";
}

// Lower GFX11 AMDGCN assembly source to GFX12 (RDNA4):
//   - Inject architected workgroup_id prologue (ttmp9 -> s2, ttmp7 -> s3/s4)
//   - Translate split waits (s_waitcnt / s_waitcnt_vscnt -> s_wait_loadcnt/storecnt/dscnt/kmcnt/expcnt)
//   - Translate split barriers (s_barrier -> s_barrier_signal -1 / s_barrier_wait -1)
//   - Translate cache control & coherence flags (buffer_gl0_inv -> global_inv scope:SCOPE_DEV,
//     drop s_gl1_inv, glc/dlc/slc -> scope:SCOPE_DEV)
//   - Insert s_wait_alu depctr_va_sdst(0) after v_readfirstlane_b32 / v_readlane_b32
//   - Stub GFX11-only 8-VGPR MoE *_id_wmma kernels (gated off at dispatch when state->is_gfx12)
static void lower_gfx11_to_gfx12(std::string & asm_src) {
    auto is_gfx11_only_moe_wmma = [](const std::string & name) -> bool {
        return name == "mul_mat_id_wmma_q8_0" ||
               name == "bitcos_mul_mat_id_wmma";
    };

    std::string out;
    out.reserve(asm_src.size() + 65536);
    size_t pos = 0;
    bool in_kernel = false;
    bool is_stub = false;
    bool has_wg_x = false, has_wg_y = false, has_wg_z = false;
    bool emitted_prologue = false;

    while (pos < asm_src.size()) {
        size_t nl = asm_src.find('\n', pos);
        if (nl == std::string::npos) nl = asm_src.size();
        std::string line = asm_src.substr(pos, nl - pos);
        pos = (nl < asm_src.size()) ? nl + 1 : nl;

        if (line.rfind(".kernel ", 0) == 0) {
            in_kernel = true;
            std::string kname = line.substr(8);
            while (!kname.empty() && (kname.back() == ' ' || kname.back() == '\t' || kname.back() == '\r')) {
                kname.pop_back();
            }
            is_stub = is_gfx11_only_moe_wmma(kname);
            has_wg_x = has_wg_y = has_wg_z = false;
            emitted_prologue = false;
            out += line;
            out += '\n';
            continue;
        }
        if (line.rfind(".end_kernel", 0) == 0) {
            if (is_stub && !emitted_prologue) {
                out += "  s_endpgm\n";
            }
            in_kernel = false;
            is_stub = false;
            out += line;
            out += '\n';
            continue;
        }
        if (!in_kernel) {
            out += line;
            out += '\n';
            continue;
        }

        size_t f = line.find_first_not_of(" \t\r");
        if (f == std::string::npos || line[f] == ';') {
            if (!is_stub) {
                out += line;
                out += '\n';
            }
            continue;
        }

        size_t semi = line.find(';');
        std::string code = (semi == std::string::npos) ? line.substr(f) : line.substr(f, semi - f);
        while (!code.empty() && (code.back() == ' ' || code.back() == '\t' || code.back() == '\r')) {
            code.pop_back();
        }
        if (code.empty()) {
            if (!is_stub) {
                out += line;
                out += '\n';
            }
            continue;
        }
        const bool is_label = (code.back() == ':');
        if (code[0] == '.' && !is_label) {
            if (code.rfind(".workgroup_id", 0) == 0) {
                size_t p = 13;
                while (p < code.size()) {
                    while (p < code.size() && (code[p] == ' ' || code[p] == '\t')) ++p;
                    if (p >= code.size()) break;
                    size_t e = p;
                    while (e < code.size() && code[e] != ' ' && code[e] != '\t') ++e;
                    std::string tok = code.substr(p, e - p);
                    if (tok == "x") has_wg_x = true;
                    else if (tok == "y") has_wg_y = true;
                    else if (tok == "z") has_wg_z = true;
                    p = e;
                }
            }
            out += line;
            out += '\n';
            continue;
        }

        if (is_stub) {
            if (!emitted_prologue) {
                out += "  s_endpgm\n";
                emitted_prologue = true;
            }
            continue;
        }

        if (!emitted_prologue) {
            emitted_prologue = true;
            int reg = 2;
            if (has_wg_x) {
                out += "  s_mov_b32 s" + std::to_string(reg++) + ", ttmp9\n";
            }
            if (has_wg_y) {
                if (has_wg_z) {
                    out += "  s_and_b32 s" + std::to_string(reg++) + ", ttmp7, 0xffff\n";
                } else {
                    out += "  s_mov_b32 s" + std::to_string(reg++) + ", ttmp7\n";
                }
            }
            if (has_wg_z) {
                out += "  s_lshr_b32 s" + std::to_string(reg++) + ", ttmp7, 16\n";
            }
        }

        if (is_label) {
            out += line;
            out += '\n';
            continue;
        }

        size_t sp = code.find_first_of(" \t");
        std::string mnem = (sp == std::string::npos) ? code : code.substr(0, sp);
        std::string rest = (sp == std::string::npos) ? std::string() : code.substr(sp);

        if (mnem == "buffer_gl0_inv") {
            out += "  global_inv scope:SCOPE_DEV\n";
            continue;
        }
        if (mnem == "s_gl1_inv") {
            continue;
        }
        if (mnem == "s_barrier") {
            out += "  s_barrier_signal -1\n  s_barrier_wait -1\n";
            continue;
        }
        if (mnem == "s_waitcnt_vscnt") {
            unsigned cnt = 0;
            size_t comma = rest.find(',');
            if (comma != std::string::npos) {
                cnt = static_cast<unsigned>(std::strtoul(rest.c_str() + comma + 1, nullptr, 0));
            }
            out += "  s_wait_storecnt " + std::to_string(cnt) + "\n";
            continue;
        }
        if (mnem == "s_waitcnt") {
            size_t vpos = rest.find("vmcnt(");
            if (vpos != std::string::npos) {
                unsigned n = static_cast<unsigned>(std::strtoul(rest.c_str() + vpos + 6, nullptr, 0));
                if (n > 63u) n = 63u;
                out += "  s_wait_loadcnt " + std::to_string(n) + "\n";
            }
            size_t lpos = rest.find("lgkmcnt(");
            if (lpos != std::string::npos) {
                unsigned m = static_cast<unsigned>(std::strtoul(rest.c_str() + lpos + 8, nullptr, 0));
                unsigned dm = (m > 63u) ? 63u : m;
                unsigned km = (m > 31u) ? 31u : m;
                out += "  s_wait_dscnt " + std::to_string(dm) + "\n";
                out += "  s_wait_kmcnt " + std::to_string(km) + "\n";
            }
            size_t epos = rest.find("expcnt(");
            if (epos != std::string::npos) {
                unsigned e = static_cast<unsigned>(std::strtoul(rest.c_str() + epos + 7, nullptr, 0));
                if (e > 7u) e = 7u;
                out += "  s_wait_expcnt " + std::to_string(e) + "\n";
            }
            continue;
        }

        if (mnem.rfind("global_load_", 0) == 0 || mnem.rfind("s_load_", 0) == 0 || mnem.rfind("ds_load_", 0) == 0) {
            const bool add_scope = (mnem.rfind("global_load_", 0) == 0 || mnem.rfind("s_load_", 0) == 0);
            bool had_coh = false;
            std::string rebuilt;
            rebuilt.reserve(code.size() + 20);
            size_t p = 0;
            while (p < code.size()) {
                while (p < code.size() && (code[p] == ' ' || code[p] == '\t')) ++p;
                if (p >= code.size()) break;
                size_t e = p;
                while (e < code.size() && code[e] != ' ' && code[e] != '\t') ++e;
                std::string tok = code.substr(p, e - p);
                if (tok == "glc" || tok == "dlc" || tok == "slc") {
                    had_coh = true;
                } else {
                    if (!rebuilt.empty()) rebuilt += ' ';
                    rebuilt += tok;
                }
                p = e;
            }
            if (add_scope && had_coh && rebuilt.find("scope:") == std::string::npos) {
                rebuilt += " scope:SCOPE_DEV";
            }
            out += "  ";
            out += rebuilt;
            out += '\n';
            continue;
        }

        out += line;
        out += '\n';
        if (mnem == "v_readfirstlane_b32" || mnem == "v_readlane_b32") {
            out += "  s_wait_alu depctr_va_sdst(0)\n";
        }
    }

    asm_src.swap(out);
}

static bool init_device_state_locked(kiln_device_state * state) {
    if (state->initialized) {
        return state->available;
    }
    state->initialized = true;

    const char * gpu_node = std::getenv("GGML_KILN_GPU_NODE");
    const char * npu_node = std::getenv("GGML_KILN_NPU_NODE");
    if (gpu_node && !gpu_node[0]) gpu_node = nullptr;
    if (npu_node && !npu_node[0]) npu_node = nullptr;

    int rc = kiln_hetero_open(&state->hetero, gpu_node, npu_node, KILN_HETERO_REQUIRE_GPU);
    if (rc != 0 || !state->hetero) {
        GGML_LOG_DEBUG("KILN: no AMD GPU available (rc=%d)\n", rc);
        return false;
    }

    state->gpu     = kiln_hetero_gpu(state->hetero);
    state->npu     = kiln_hetero_npu(state->hetero);
    state->has_npu = (state->npu != nullptr);

    struct kiln_gpu_ip_info gfx_ip = {};
    if (kiln_gpu_ip_info(state->gpu, KILN_HW_IP_GFX, 0, &gfx_ip) == 0) {
        if (gfx_ip.major != 11u && gfx_ip.major != 12u) {
            GGML_LOG_WARN("KILN: GPU GFX IP %u.%u is not GFX11/GFX12 (in-process kernels require GFX11 or GFX12)\n",
                          gfx_ip.major, gfx_ip.minor);
            kiln_hetero_close(state->hetero);
            state->hetero = nullptr;
            state->gpu = nullptr;
            state->npu = nullptr;
            return false;
        }
        state->is_gfx12 = (gfx_ip.major == 12u);
    }

    (void) kiln_gpu_get_identity(state->gpu, &state->gpu_id);
    if (state->has_npu) {
        (void) kiln_npu_info(state->npu, &state->npu_id);
    }

    struct kiln_gpu_memory mem = {};
    if (kiln_gpu_get_memory(state->gpu, &mem) == 0) {
        // Strix Halo / APUs expose an NPU or a small UMA VRAM carveout beside a large GTT pool;
        // discrete GFX12 GPUs (e.g. Radeon AI PRO R9700, 32 GiB VRAM) are dedicated VRAM GPUs.
        state->is_igpu = state->has_npu || (!state->is_gfx12 && mem.gtt_total > mem.vram_total);
    } else {
        state->is_igpu = state->has_npu;
    }

    state->target_name = detect_gfx_target(state->gpu);
    if (state->target_name.rfind("gfx12", 0) == 0) {
        state->is_gfx12 = true;
    }

    // GFX12 requires KFD AQL queues for compute. When co-linked with ROCm/HIP in the
    // same process, libhsa-runtime64 binds /dev/kfd to its own DRM VM first, so probing
    // KFD here avoids advertising a duplicate KILN0 device that would fault on dispatch.
    if (state->is_gfx12) {
        kiln_gpu_graph * probe = nullptr;
        if (kiln_gpu_graph_begin(state->gpu, &probe) != 0) {
            GGML_LOG_INFO("KILN: skipping %s (KFD queue unavailable; another runtime such as ROCm/HIP likely owns /dev/kfd)\n",
                          state->target_name.c_str());
            kiln_hetero_close(state->hetero);
            state->hetero = nullptr;
            state->gpu = nullptr;
            state->npu = nullptr;
            return false;
        }
        (void) kiln_gpu_graph_end(state->gpu, probe);
        kiln_gpu_graph_destroy(probe);
    }

    // Assemble the full GFX11 kernel suite in memory (zero ROCm/HIP/LLVM required).
    // Apply shader-level glc/dlc coherence by default so KFD async dispatches can use
    // zero-MEC-stall acquire_scope=0 while staying 100% GL2-coherent across all CUs.
    // Read-only weight tiles in WMMA/tile64 prefill GEMMs skip glc/dlc so GL0/GL1 stays hot.
    std::string asm_src = ggml_kiln::build_gfx11_kernel_source(state->target_name.c_str());
    const char * coh = std::getenv("GGML_KILN_COH");
    const bool is_none = (coh && std::strcmp(coh, "none") == 0);
    const bool is_inv  = (coh && std::strcmp(coh, "inv")  == 0);
    const bool is_glc  = !is_none && !is_inv;
    state->shader_glc_coherent = is_glc || is_inv;
    if (is_glc || is_inv) {
        std::string out;
        out.reserve(asm_src.size() + 24576);
        size_t pos = 0;
        bool in_kernel = false;
        bool is_prefill_gemm = false;
        std::string cur_kname;
        bool emitted_inv = false;
        while (pos < asm_src.size()) {
            size_t nl = asm_src.find('\n', pos);
            if (nl == std::string::npos) nl = asm_src.size();
            std::string line = asm_src.substr(pos, nl - pos);
            pos = (nl < asm_src.size()) ? nl + 1 : nl;
            if (line.rfind(".kernel ", 0) == 0) {
                in_kernel = true;
                emitted_inv = false;
                cur_kname = line.substr(8);
                is_prefill_gemm = (cur_kname.find("mul_mat_wmma_") != std::string::npos ||
                                   cur_kname.find("mul_mat_tile64_") != std::string::npos ||
                                   cur_kname.find("mul_mat_vec4_") != std::string::npos ||
                                   cur_kname.find("mul_mat_vec1_") != std::string::npos ||
                                   cur_kname.find("mul_mat_w32_") != std::string::npos ||
                                   cur_kname.find("mul_mat_id_vec4_") != std::string::npos ||
                                   cur_kname.find("mul_mat_id_w32_") != std::string::npos ||
                                   cur_kname.find("mul_mat_glu_") != std::string::npos ||
                                   cur_kname.find("mul_mat_id_glu_") != std::string::npos ||
                                   cur_kname.find("mul_mat_id_wsum_") != std::string::npos ||
                                   cur_kname == "bitcos_mul_mat_f32" ||
                                   cur_kname == "flute_lut_mul_mat" ||
                                   cur_kname == "qtip_mul_mat_r4" ||
                                   cur_kname == "qtip_mul_mat_r2" ||
                                   cur_kname.find("_wmma") != std::string::npos ||
                                   cur_kname.find("_t8") != std::string::npos ||
                                   cur_kname.find("_t16") != std::string::npos ||
                                   cur_kname.find("_t32") != std::string::npos ||
                                   cur_kname == "flash_attn_w32_d128" ||
                                   cur_kname == "flash_attn_w32_d256" ||
                                   cur_kname == "flash_attn_splitk_d256" ||
                                   cur_kname == "flash_attn_ext_f32" ||
                                   cur_kname == "cpy_transpose_f32" ||
                                   cur_kname == "solve_tri_f32" ||
                                   cur_kname == "rms_norm_f32" ||
                                   cur_kname == "layer_norm_f32" ||
                                   cur_kname == "rms_norm_fused_f32" ||
                                   cur_kname == "hc_combine_rms_norm_f32" ||
                                   cur_kname == "hc_combine_rms_norm_1wg_f32" ||
                                   cur_kname == "dsv4_moe_wsum_add_mul_sig_f32" ||
                                   cur_kname == "moe_wsum_shexp_hc_combine_rms_norm_f32" ||
                                   cur_kname == "rms_norm_mul_sig_d128_f32" ||
                                   cur_kname == "hc_up_gate_mean_q8_0" ||
                                   cur_kname == "hc_up_gate_mean_q8_0_m3" ||
                                   cur_kname == "hc_up_gate_mean_q8_0_m4" ||
                                   cur_kname == "hc_up_gate_mean_q4_K" ||
                                   cur_kname == "mul_mat_w32_q4_K_r2" ||
                                   cur_kname == "quantize_f32_to_q8_1_fast" ||
                                   cur_kname == "mul_mat_w32_q4_K_q8_r2" ||
                                   cur_kname == "mul_mat_qkv3_q4_K_q8_r2" ||
                                   cur_kname == "mul_mat_glu_q4_K_q8" ||
                                   cur_kname == "mul_mat_vec1_q4_K_q8" ||
                                   cur_kname == "mul_mat_id_w32_q4_K_q8_bias_se_r2" ||
                                   cur_kname == "mul_mat_id_glu_q8out_q4_K_bias_se" ||
                                   cur_kname == "mul_mat_id_w32_q4_K_q8_k512_r4" ||
                                   cur_kname == "mul_mat_w32_q4_K_q8_r2_w1" ||
                                   cur_kname == "mul_mat_w32_q8_0_q8_r2_w1" ||
                                   cur_kname == "mul_mat_w32_q4_K_k512_r4_lds" ||
                                   cur_kname == "mul_mat_id_glu_w32_q4_K_q8_bias_se_r2" ||
                                   cur_kname == "mul_mat_id_w32_q4_K_k512_r8_lds" ||
                                   cur_kname == "hc_up_gate_mean_q4_K_q8" ||
                                   cur_kname.find("pq4_1") != std::string::npos ||
                                   cur_kname == "quantize_f32_to_q8_pq128" ||
                                   cur_kname == "fwht128_f32_to_f32" ||
                                   cur_kname == "mul_mat_qkv3_q4_K_r2" ||
                                   cur_kname == "mul_mat_glu_q4_K" ||
                                   cur_kname == "mul_mat_vec1_q4_K" ||
                                   cur_kname == "mul_mat_vec1_f32" ||
                                   cur_kname == "mul_mat_qkv3_q6_K_r2" ||
                                   cur_kname == "mul_mat_qkv3_q6_K_r2_m5" ||
                                   cur_kname == "mul_mat_qkv3_q6_K_r2_m3" ||
                                   cur_kname == "mul_mat_qkv3_q6_K_r4_m3" ||
                                   cur_kname == "mul_mat_qkv3_q6_K_r4_m4" ||
                                   cur_kname == "fill_f32" ||
                                   cur_kname == "ssm_conv_f32" ||
                                   cur_kname == "ssm_conv_tile16_f32" ||
                                   cur_kname == "kda_conv_f32" ||
                                   cur_kname == "kda_step_reg128_f32" ||
                                   cur_kname == "kda_step_reg128_f16s" ||
                                   cur_kname == "gated_delta_net_f32" ||
                                   cur_kname == "super_expert_blend_f32" ||
                                   cur_kname.rfind("zaya_", 0) == 0 ||
                                   cur_kname == "mul_mat_qkv4_q8_0" ||
                                   cur_kname == "mul_mat_qkv4_q6_K" ||
                                   cur_kname == "inkling_sconv_bs1_f32" ||
                                   cur_kname == "argmax_f32");
            } else if (line.rfind(".end_kernel", 0) == 0) {
                in_kernel = false;
                is_prefill_gemm = false;
                cur_kname.clear();
            }
            if (in_kernel && is_inv && !emitted_inv) {
                size_t f = line.find_first_not_of(" \t");
                if (f != std::string::npos && line[f] != '.' && line[f] != ';') {
                    out += "  buffer_gl0_inv\n  s_gl1_inv\n  s_dcache_inv\n";
                    emitted_inv = true;
                }
            }
            if (in_kernel && is_glc) {
                size_t semi = line.find(';');
                std::string code = (semi == std::string::npos) ? line : line.substr(0, semi);
                const bool is_gload = (code.find("global_load_") != std::string::npos);
                const bool is_sload = (code.find("s_load_") != std::string::npos) &&
                                      (code.find("s[0:1]") == std::string::npos);
                // Prefill WMMA/tile64/_t8 GEMMs skip per-load glc/dlc for full GL0/GL1 reuse
                // and emit barrier=2 (hardware acquire_scope=1) once per dispatch.
                // Decode quant/MoE kernels skip glc/dlc ONLY on strictly read-only weight/LUT/CSR pointers.
                bool is_ro_wload = false;
                if (is_gload || is_sload) {
                    if (cur_kname == "flute_lut_mul_mat") {
                        is_ro_wload = (code.find("s[8:9]") != std::string::npos ||
                                       code.find("s[10:11]") != std::string::npos ||
                                       code.find("s[12:13]") != std::string::npos ||
                                       code.find("s[18:19]") != std::string::npos);
                    } else if (cur_kname == "qtip_mul_mat_r4" || cur_kname == "qtip_mul_mat_r2") {
                        is_ro_wload = (code.find("s[8:9]") != std::string::npos ||
                                       code.find("s[10:11]") != std::string::npos ||
                                       code.find("s[12:13]") != std::string::npos ||
                                       code.find("s[14:15]") != std::string::npos);
                    } else if (cur_kname == "svdquant_l2_f32") {
                        is_ro_wload = (code.find("s[10:11]") != std::string::npos);
                    } else if (cur_kname == "sparse_csr_mul_mat_f32") {
                        is_ro_wload = (code.find("s[8:9]") != std::string::npos ||
                                       code.find("s[10:11]") != std::string::npos ||
                                       code.find("s[12:13]") != std::string::npos);
                    } else if (cur_kname == "bitcos_mul_mat_f32") {
                        is_ro_wload = (code.find("s[8:9]") != std::string::npos ||
                                       code.find("s[10:11]") != std::string::npos ||
                                       code.find("s[12:13]") != std::string::npos ||
                                       code.find("s[14:15]") != std::string::npos ||
                                       code.find("s[20:21]") != std::string::npos);
                    } else if (cur_kname.find("mul_mat_vec4_") != std::string::npos ||
                               cur_kname.find("mul_mat_vec1_") != std::string::npos ||
                               cur_kname.find("mul_mat_w32_") != std::string::npos ||
                               cur_kname.find("mul_mat_id_vec4_") != std::string::npos ||
                               cur_kname.find("mul_mat_id_w32_") != std::string::npos ||
                               cur_kname.find("mul_mat_glu_") != std::string::npos ||
                               cur_kname.find("mul_mat_id_glu_") != std::string::npos ||
                               cur_kname.find("mul_mat_id_wsum_") != std::string::npos) {
                        const bool ro_weight_type =
                            (cur_kname.find("q8_0") != std::string::npos ||
                             cur_kname.find("q6_K") != std::string::npos ||
                             cur_kname.find("q4_K") != std::string::npos ||
                             cur_kname.find("q4_0") != std::string::npos ||
                             cur_kname.find("bf16") != std::string::npos);
                        if (ro_weight_type && is_gload) {
                            is_ro_wload = (code.find("s[8:9]") != std::string::npos ||
                                           code.find("s[10:11]") != std::string::npos ||
                                           code.find("s[12:13]") != std::string::npos ||
                                           code.find("s[14:15]") != std::string::npos);
                        }
                    } else if (cur_kname.find("mul_mat_id_") != std::string::npos) {
                        is_ro_wload = (code.find("s[8:9]") != std::string::npos);
                    }
                }
                const bool skip_weight = is_prefill_gemm || is_ro_wload;
                if ((is_gload || is_sload) && !skip_weight && code.find("glc") == std::string::npos) {
                    while (!code.empty() && (code.back() == ' ' || code.back() == '\t')) code.pop_back();
                    code += " glc dlc";
                    line = (semi == std::string::npos) ? code : (code + " " + line.substr(semi));
                }
            }
            out += line;
            out += '\n';
        }
        asm_src.swap(out);
    }
    if (state->is_gfx12) {
        lower_gfx11_to_gfx12(asm_src);
    }
    unsigned char * co_img = nullptr;
    size_t co_size = 0;
    struct kiln_co_diag diag = {};
    rc = kiln_co_assemble_source(asm_src.c_str(), &co_img, &co_size, &diag);
    if (rc != 0 || !co_img) {
        GGML_LOG_ERROR("KILN: failed to assemble %s kernels for %s (rc=%d, line=%u: %s | '%s')\n",
                       state->is_gfx12 ? "GFX12" : "GFX11", state->target_name.c_str(),
                       rc, diag.line, diag.message, diag.text);
        kiln_hetero_close(state->hetero);
        state->hetero = nullptr;
        state->gpu = nullptr;
        state->npu = nullptr;
        return false;
    }

    rc = kiln_gpu_code_object_load(state->gpu, co_img, co_size, &state->code_obj);
    std::free(co_img);
    if (rc != 0 || !state->code_obj) {
        GGML_LOG_ERROR("KILN: failed to load %s code object (rc=%d)\n",
                       state->is_gfx12 ? "GFX12" : "GFX11", rc);
        kiln_hetero_close(state->hetero);
        state->hetero = nullptr;
        state->gpu = nullptr;
        state->npu = nullptr;
        return false;
    }

    auto find_k = [&](const char * name) -> int {
        int idx = kiln_gpu_code_object_find_kernel(state->code_obj, name);
        if (idx < 0) {
            GGML_LOG_ERROR("KILN: missing kernel '%s' in assembled code object\n", name);
        } else {
            const size_t ui = static_cast<size_t>(idx);
            if (state->prof_k_names.size() <= ui) {
                state->prof_k_names.resize(ui + 1);
                state->prof_k_calls.resize(ui + 1, 0);
                state->prof_k_barriers.resize(ui + 1, 0);
                state->prof_k_ns.resize(ui + 1, 0);
            }
            state->prof_k_names[ui] = name;
        }
        return idx;
    };

    state->kernels.mul_mat_f32  = find_k("mul_mat_f32");
    state->kernels.mul_mat_f16  = find_k("mul_mat_f16");
    state->kernels.mul_mat_bf16 = find_k("mul_mat_bf16");
    state->kernels.mul_mat_q8_0 = find_k("mul_mat_q8_0");
    state->kernels.mul_mat_q4_0 = find_k("mul_mat_q4_0");
    state->kernels.bin_2d_f32      = find_k("bin_2d_f32");
    state->kernels.bin_2d_vec4_f32 = find_k("bin_2d_vec4_f32");
    state->kernels.add_mul_sig_f32 = find_k("add_mul_sig_f32");
    state->kernels.scale_f32         = find_k("scale_f32");
    state->kernels.scale_strided_f32 = find_k("scale_strided_f32");
    state->kernels.unary_f32         = find_k("unary_f32");
    state->kernels.glu_2d_f32   = find_k("glu_2d_f32");
    state->kernels.rms_norm_f32       = find_k("rms_norm_f32");
    state->kernels.layer_norm_f32     = find_k("layer_norm_f32");
    state->kernels.rms_norm_fused_f32 = find_k("rms_norm_fused_f32");
    state->kernels.soft_max_f32       = find_k("soft_max_f32");
    state->kernels.cpy_2d       = find_k("cpy_2d");
    state->kernels.get_rows     = find_k("get_rows");
    state->kernels.set_rows     = find_k("set_rows");

    state->kernels.mul_mat_vec4_f32     = find_k("mul_mat_vec4_f32");
    state->kernels.mul_mat_vec4_f16     = find_k("mul_mat_vec4_f16");
    state->kernels.mul_mat_vec4_bf16    = find_k("mul_mat_vec4_bf16");
    state->kernels.mul_mat_vec4_q8_0    = find_k("mul_mat_vec4_q8_0");
    state->kernels.mul_mat_vec4_q4_0    = find_k("mul_mat_vec4_q4_0");
    state->kernels.mul_mat_vec4_mxfp4   = find_k("mul_mat_vec4_mxfp4");
    state->kernels.mul_mat_vec4_q4_K    = find_k("mul_mat_vec4_q4_K");
    state->kernels.mul_mat_vec4_q6_K    = find_k("mul_mat_vec4_q6_K");

    state->kernels.mul_mat_id_vec4_f32  = find_k("mul_mat_id_vec4_f32");
    state->kernels.mul_mat_id_vec4_f16  = find_k("mul_mat_id_vec4_f16");
    state->kernels.mul_mat_id_vec4_bf16 = find_k("mul_mat_id_vec4_bf16");
    state->kernels.mul_mat_id_vec4_q8_0 = find_k("mul_mat_id_vec4_q8_0");
    state->kernels.mul_mat_id_vec4_q8_0_se = find_k("mul_mat_id_vec4_q8_0_se");
    state->kernels.mul_mat_id_vec4_q4_0 = find_k("mul_mat_id_vec4_q4_0");
    state->kernels.mul_mat_id_vec4_mxfp4 = find_k("mul_mat_id_vec4_mxfp4");
    state->kernels.mul_mat_id_vec4_q4_K = find_k("mul_mat_id_vec4_q4_K");
    state->kernels.mul_mat_id_vec4_q6_K = find_k("mul_mat_id_vec4_q6_K");

    state->kernels.mul_mat_tile64_f32   = find_k("mul_mat_tile64_f32");
    state->kernels.mul_mat_tile64_f16   = find_k("mul_mat_tile64_f16");
    state->kernels.mul_mat_tile64_bf16  = find_k("mul_mat_tile64_bf16");
    state->kernels.mul_mat_tile64_q8_0  = find_k("mul_mat_tile64_q8_0");

    state->kernels.mul_mat_w32_f32      = find_k("mul_mat_w32_f32");
    state->kernels.mul_mat_w32_q8_0     = find_k("mul_mat_w32_q8_0");
    state->kernels.mul_mat_w32_r8_q8_0  = find_k("mul_mat_w32_r8_q8_0");
    state->kernels.mul_mat_w32_q4_K     = find_k("mul_mat_w32_q4_K");
    state->kernels.mul_mat_w32_q4_K_r2  = find_k("mul_mat_w32_q4_K_r2");
    state->kernels.quantize_f32_to_q8_1_fast = find_k("quantize_f32_to_q8_1_fast");
    state->kernels.mul_mat_w32_q4_K_q8_r2    = find_k("mul_mat_w32_q4_K_q8_r2");
    state->kernels.mul_mat_qkv3_q4_K_q8_r2   = find_k("mul_mat_qkv3_q4_K_q8_r2");
    state->kernels.mul_mat_glu_q4_K_q8       = find_k("mul_mat_glu_q4_K_q8");
    state->kernels.mul_mat_vec1_q4_K_q8      = find_k("mul_mat_vec1_q4_K_q8");
    state->kernels.mul_mat_id_w32_q4_K_q8_bias_se_r2 = find_k("mul_mat_id_w32_q4_K_q8_bias_se_r2");
    state->kernels.mul_mat_id_glu_q8out_q4_K_bias_se = find_k("mul_mat_id_glu_q8out_q4_K_bias_se");
    state->kernels.mul_mat_id_w32_q4_K_q8_k512_r4    = find_k("mul_mat_id_w32_q4_K_q8_k512_r4");
    state->kernels.mul_mat_w32_q4_K_q8_r2_w1         = find_k("mul_mat_w32_q4_K_q8_r2_w1");
    state->kernels.mul_mat_w32_q8_0_q8_r2_w1         = find_k("mul_mat_w32_q8_0_q8_r2_w1");
    state->kernels.mul_mat_w32_q4_K_k512_r4_lds      = find_k("mul_mat_w32_q4_K_k512_r4_lds");
    state->kernels.mul_mat_id_glu_w32_q4_K_q8_bias_se_r2 = find_k("mul_mat_id_glu_w32_q4_K_q8_bias_se_r2");
    state->kernels.mul_mat_id_w32_q4_K_k512_r8_lds       = find_k("mul_mat_id_w32_q4_K_k512_r8_lds");
    state->kernels.hc_up_gate_mean_q4_K_q8   = find_k("hc_up_gate_mean_q4_K_q8");
    state->kernels.mul_mat_qkv3_q4_K_r2 = find_k("mul_mat_qkv3_q4_K_r2");
    state->kernels.mul_mat_glu_q4_K     = find_k("mul_mat_glu_q4_K");
    state->kernels.mul_mat_vec1_q4_K    = find_k("mul_mat_vec1_q4_K");
    state->kernels.hc_up_gate_mean_q4_K = find_k("hc_up_gate_mean_q4_K");
    state->kernels.mul_mat_w32_q5_K     = find_k("mul_mat_w32_q5_K");
    state->kernels.mul_mat_w32_q6_K     = find_k("mul_mat_w32_q6_K");
    state->kernels.mul_mat_w32_q6_K_1w  = find_k("mul_mat_w32_q6_K_1w");
    state->kernels.mul_mat_w32_q6_K_r2  = find_k("mul_mat_w32_q6_K_r2");
    state->kernels.mul_mat_w32_q6_K_m8  = find_k("mul_mat_w32_q6_K_m8");
    state->kernels.mul_mat_w32_q6_K_r2_m5 = find_k("mul_mat_w32_q6_K_r2_m5");
    state->kernels.mul_mat_w32_q6_K_r2_m3 = find_k("mul_mat_w32_q6_K_r2_m3");
    state->kernels.mul_mat_w32_q6_K_r4_m3 = find_k("mul_mat_w32_q6_K_r4_m3");
    state->kernels.mul_mat_w32_q6_K_r4_m4 = find_k("mul_mat_w32_q6_K_r4_m4");
    state->kernels.mul_mat_w32_q8_0_m8  = find_k("mul_mat_w32_q8_0_m8");
    state->kernels.mul_mat_w32_q8_0_r2_m5 = find_k("mul_mat_w32_q8_0_r2_m5");
    state->kernels.mul_mat_w32_q8_0_r2_m3 = find_k("mul_mat_w32_q8_0_r2_m3");
    state->kernels.mul_mat_small_k_f32  = find_k("mul_mat_small_k_f32");
    state->kernels.mul_mat_small_kn_f32 = find_k("mul_mat_small_kn_f32");
    state->kernels.mul_mat_id_w32_q8_0  = find_k("mul_mat_id_w32_q8_0");
    state->kernels.mul_mat_id_w32_q4_K  = find_k("mul_mat_id_w32_q4_K");
    state->kernels.mul_mat_id_w32_q4_K_r2 = find_k("mul_mat_id_w32_q4_K_r2");
    state->kernels.mul_mat_id_w32_q4_K_bias_se = find_k("mul_mat_id_w32_q4_K_bias_se");
    state->kernels.mul_mat_id_w32_q4_K_bias_se_r2 = find_k("mul_mat_id_w32_q4_K_bias_se_r2");
    state->kernels.mul_mat_id_t8_q4_K_bias_se = find_k("mul_mat_id_t8_q4_K_bias_se");
    state->kernels.mul_mat_id_t8_q4_K_bias_se_r2_m5 = find_k("mul_mat_id_t8_q4_K_bias_se_r2_m5");
    state->kernels.mul_mat_id_t8_q4_K_bias_se_r4_m4 = find_k("mul_mat_id_t8_q4_K_bias_se_r4_m4");
    state->kernels.mul_mat_id_glu_t8_q4_K_bias_se_m5 = find_k("mul_mat_id_glu_t8_q4_K_bias_se_m5");
    state->kernels.mul_mat_id_glu_w32_q4_K = find_k("mul_mat_id_glu_w32_q4_K");

    state->kernels.mul_mat_wmma_f32     = find_k("mul_mat_wmma_f32");
    state->kernels.mul_mat_wmma_f16     = find_k("mul_mat_wmma_f16");
    state->kernels.mul_mat_wmma_bf16    = find_k("mul_mat_wmma_bf16");
    state->kernels.mul_mat_wmma_q8_0    = find_k("mul_mat_wmma_q8_0");
    state->kernels.mul_mat_wmma_q4_K    = find_k("mul_mat_wmma_q4_K");
    state->kernels.mul_mat_wmma_q6_K    = find_k("mul_mat_wmma_q6_K");
    state->kernels.mul_mat_wmma_f16_m16  = find_k("mul_mat_wmma_f16_m16");
    state->kernels.mul_mat_wmma_bf16_m16 = find_k("mul_mat_wmma_bf16_m16");
    state->kernels.mul_mat_wmma_q8_0_m16 = find_k("mul_mat_wmma_q8_0_m16");

    state->kernels.mul_mat_glu_f32      = find_k("mul_mat_glu_f32");
    state->kernels.mul_mat_glu_q8_0     = find_k("mul_mat_glu_q8_0");
    state->kernels.mul_mat_glu_q6_K     = find_k("mul_mat_glu_q6_K");
    state->kernels.mul_mat_glu_q6_K_m5  = find_k("mul_mat_glu_q6_K_m5");
    state->kernels.mul_mat_glu_q6_K_m3  = find_k("mul_mat_glu_q6_K_m3");
    state->kernels.mul_mat_id_glu_q8_0  = find_k("mul_mat_id_glu_q8_0");
    state->kernels.mul_mat_id_wsum_q8_0 = find_k("mul_mat_id_wsum_q8_0");
    state->kernels.mul_mat_vec1_q8_0    = find_k("mul_mat_vec1_q8_0");
    state->kernels.mul_mat_vec1_q8_0_m5 = find_k("mul_mat_vec1_q8_0_m5");
    state->kernels.mul_mat_vec1_f32     = find_k("mul_mat_vec1_f32");
    state->kernels.mul_mat_vec1_bf16    = find_k("mul_mat_vec1_bf16");
    state->kernels.mul_mat_qkv3_q6_K_r2 = find_k("mul_mat_qkv3_q6_K_r2");
    state->kernels.mul_mat_qkv3_q6_K_r2_m5 = find_k("mul_mat_qkv3_q6_K_r2_m5");
    state->kernels.mul_mat_qkv3_q6_K_r2_m3 = find_k("mul_mat_qkv3_q6_K_r2_m3");
    state->kernels.mul_mat_qkv3_q6_K_r4_m3 = find_k("mul_mat_qkv3_q6_K_r4_m3");
    state->kernels.mul_mat_qkv3_q6_K_r4_m4 = find_k("mul_mat_qkv3_q6_K_r4_m4");
    state->kernels.mul_mat_id_t8_q8_0   = find_k("mul_mat_id_t8_q8_0");
    state->kernels.mul_mat_id_t8_bf16   = find_k("mul_mat_id_t8_bf16");
    state->kernels.mul_mat_id_t8_f16    = find_k("mul_mat_id_t8_f16");
    state->kernels.mul_mat_w32_r1_bf16  = find_k("mul_mat_w32_r1_bf16");
    state->kernels.mul_mat_w32_r4_bf16  = find_k("mul_mat_w32_r4_bf16");
    state->kernels.mul_mat_w32_bf16_r16 = find_k("mul_mat_w32_bf16_r16");
    state->kernels.mul_mat_w32_r1_f16   = find_k("mul_mat_w32_r1_f16");
    state->kernels.mul_mat_w32_r4_f16   = find_k("mul_mat_w32_r4_f16");
    state->kernels.mul_mat_w32_f16_r16  = find_k("mul_mat_w32_f16_r16");
    state->kernels.mul_mat_id_w32_r4_bf16 = find_k("mul_mat_id_w32_r4_bf16");
    state->kernels.mul_mat_id_w32_r4_f16  = find_k("mul_mat_id_w32_r4_f16");
    state->kernels.mul_mat_id_wmma_bf16 = find_k("mul_mat_id_wmma_bf16");
    state->kernels.mul_mat_id_wmma_f16  = find_k("mul_mat_id_wmma_f16");
    state->kernels.mul_mat_id_wmma_q8_0 = find_k("mul_mat_id_wmma_q8_0");
    state->kernels.mul_mat_id_wmma_q8_0_t32 = find_k("mul_mat_id_wmma_q8_0_t32");
    state->kernels.mul_mat_id_w32_mxfp4     = find_k("mul_mat_id_w32_mxfp4");
    state->kernels.mul_mat_id_wmma_mxfp4_t32 = find_k("mul_mat_id_wmma_mxfp4_t32");
    state->kernels.mul_mat_id_wmma_q4_K_t32 = find_k("mul_mat_id_wmma_q4_K_t32");
    state->kernels.quantize_f32_to_q8_pq128 = find_k("quantize_f32_to_q8_pq128");
    state->kernels.fwht128_f32_to_f32       = find_k("fwht128_f32_to_f32");
    state->kernels.mul_mat_w32_pq4_1_q8_r2  = find_k("mul_mat_w32_pq4_1_q8_r2");
    state->kernels.mul_mat_w32_pq4_1_q8_r2_w1 = find_k("mul_mat_w32_pq4_1_q8_r2_w1");
    state->kernels.mul_mat_qkv3_pq4_1_q8_r2 = find_k("mul_mat_qkv3_pq4_1_q8_r2");
    state->kernels.mul_mat_glu_pq4_1_q8     = find_k("mul_mat_glu_pq4_1_q8");
    state->kernels.mul_mat_vec1_pq4_1_q8    = find_k("mul_mat_vec1_pq4_1_q8");
    state->kernels.hc_up_gate_mean_pq4_1_q8 = find_k("hc_up_gate_mean_pq4_1_q8");
    state->kernels.hc_up_gate_mean_pq4_1_q8_q8out = find_k("hc_up_gate_mean_pq4_1_q8_q8out");
    state->kernels.mul_mat_w32_pq4_1_k512_r4_lds = find_k("mul_mat_w32_pq4_1_k512_r4_lds");
    state->kernels.mul_mat_id_glu_w32_pq4_1_q8_bias_se_r2 = find_k("mul_mat_id_glu_w32_pq4_1_q8_bias_se_r2");
    state->kernels.mul_mat_id_w32_pq4_1_k512_r8_lds       = find_k("mul_mat_id_w32_pq4_1_k512_r8_lds");
    state->kernels.mul_mat_id_w32_pq4_1_q8_r2             = find_k("mul_mat_id_w32_pq4_1_q8_r2");
    state->kernels.mul_mat_wmma_pq4_1                     = find_k("mul_mat_wmma_pq4_1");
    state->kernels.mul_mat_id_wmma_pq4_1_t32              = find_k("mul_mat_id_wmma_pq4_1_t32");

    state->kernels.rope_f32             = find_k("rope_f32");
    state->kernels.gdn_gate_f32         = find_k("gdn_gate_f32");
    state->kernels.diag_mask_inf_f32    = find_k("diag_mask_inf_f32");
    state->kernels.l2_norm_f32          = find_k("l2_norm_f32");
    state->kernels.sum_rows_f32         = find_k("sum_rows_f32");
    state->kernels.argmax_f32           = find_k("argmax_f32");
    state->kernels.clamp_f32            = find_k("clamp_f32");
    state->kernels.ssm_conv_f32         = find_k("ssm_conv_f32");
    state->kernels.ssm_conv_tile16_f32  = find_k("ssm_conv_tile16_f32");
    state->kernels.repeat_2d            = find_k("repeat_2d");
    state->kernels.pad_2d_f32           = find_k("pad_2d_f32");
    state->kernels.add_id_f32           = find_k("add_id_f32");
    state->kernels.dsv4_moe_wsum_f32    = find_k("dsv4_moe_wsum_f32");
    state->kernels.fill_f32             = find_k("fill_f32");
    state->kernels.fill_b16             = find_k("fill_b16");
    state->kernels.arange_f32           = find_k("arange_f32");
    state->kernels.dsv4_hc_pre_f32      = find_k("dsv4_hc_pre_f32");
    state->kernels.dsv4_hc_post_f32     = find_k("dsv4_hc_post_f32");
    state->kernels.lightning_indexer_f32 = find_k("lightning_indexer_f32");
    state->kernels.top_k_mask_scatter   = find_k("top_k_mask_scatter");
    state->kernels.cumsum_f32           = find_k("cumsum_f32");
    state->kernels.tri_f32              = find_k("tri_f32");
    state->kernels.diag_f32             = find_k("diag_f32");
    state->kernels.solve_tri_f32        = find_k("solve_tri_f32");
    state->kernels.argsort_f32          = find_k("argsort_f32");
    state->kernels.kda_conv_f32         = find_k("kda_conv_f32");
    state->kernels.kda_step_f32         = find_k("kda_step_f32");
    state->kernels.kda_step_reg128_f32  = find_k("kda_step_reg128_f32");
    state->kernels.kda_step_reg128_f16s = find_k("kda_step_reg128_f16s");
    state->kernels.gated_delta_net_f32  = find_k("gated_delta_net_f32");
    state->kernels.topk_moe_f32         = find_k("topk_moe_f32");
    state->kernels.hc_combine_f32       = find_k("hc_combine_f32");
    state->kernels.hc_combine_rms_norm_f32 = find_k("hc_combine_rms_norm_f32");
    state->kernels.hc_combine_rms_norm_1wg_f32 = find_k("hc_combine_rms_norm_1wg_f32");
    state->kernels.dsv4_moe_wsum_add_mul_sig_f32 = find_k("dsv4_moe_wsum_add_mul_sig_f32");
    state->kernels.moe_wsum_shexp_hc_combine_rms_norm_f32 = find_k("moe_wsum_shexp_hc_combine_rms_norm_f32");
    state->kernels.rms_norm_mul_sig_d128_f32 = find_k("rms_norm_mul_sig_d128_f32");
    state->kernels.hc_gate_mean_f32     = find_k("hc_gate_mean_f32");
    state->kernels.hc_up_gate_mean_q8_0 = find_k("hc_up_gate_mean_q8_0");
    state->kernels.hc_up_gate_mean_q8_0_m3 = find_k("hc_up_gate_mean_q8_0_m3");
    state->kernels.hc_up_gate_mean_q8_0_m4 = find_k("hc_up_gate_mean_q8_0_m4");
    state->kernels.flash_attn_ext_f32   = find_k("flash_attn_ext_f32");
    state->kernels.flash_attn_w32_d128  = find_k("flash_attn_w32_d128");
    state->kernels.flash_attn_w32_d256  = find_k("flash_attn_w32_d256");
    state->kernels.flash_attn_splitk_d256   = find_k("flash_attn_splitk_d256");
    state->kernels.flash_attn_splitk_reduce = find_k("flash_attn_splitk_reduce");
    state->kernels.qtip_mul_mat_r4      = find_k("qtip_mul_mat_r4");
    state->kernels.qtip_mul_mat_r2      = find_k("qtip_mul_mat_r2");
    state->kernels.qtip_mul_mat_r4_t8   = find_k("qtip_mul_mat_r4_t8");
    state->kernels.qtip_mul_mat_r2_t8   = find_k("qtip_mul_mat_r2_t8");
    state->kernels.qtip_mul_mat_r4_id_t8 = find_k("qtip_mul_mat_r4_id_t8");
    state->kernels.qtip_mul_mat_r2_id_t8 = find_k("qtip_mul_mat_r2_id_t8");
    state->kernels.qtip_mul_mat_r2_id_wmma = find_k("qtip_mul_mat_r2_id_wmma");
    state->kernels.qtip_mul_mat_r2_wmma_m64 = find_k("qtip_mul_mat_r2_wmma_m64");
    state->kernels.flute_lut_mul_mat    = find_k("flute_lut_mul_mat");
    state->kernels.flute_lut_mul_mat_t8 = find_k("flute_lut_mul_mat_t8");
    state->kernels.flute_lut_mul_mat_id_t8 = find_k("flute_lut_mul_mat_id_t8");
    state->kernels.flute_lut_mul_mat_id_wmma = find_k("flute_lut_mul_mat_id_wmma");
    state->kernels.flute_lut_mul_mat_wmma_m64 = find_k("flute_lut_mul_mat_wmma_m64");
    state->kernels.svdquant_l2_f32      = find_k("svdquant_l2_f32");
    state->kernels.sparse_csr_mul_mat   = find_k("sparse_csr_mul_mat_f32");
    state->kernels.super_expert_route   = find_k("super_expert_route");
    state->kernels.super_expert_blend_f32 = find_k("super_expert_blend_f32");
    state->kernels.zaya_res_scale_f32   = find_k("zaya_res_scale_f32");
    state->kernels.moe_plan_t8          = find_k("moe_plan_t8");
    state->kernels.moe_plan_t16         = find_k("moe_plan_t16");
    state->kernels.moe_plan_t32         = find_k("moe_plan_t32");
    state->kernels.bitcos_mul_mat_f32   = find_k("bitcos_mul_mat_f32");
    state->kernels.bitcos_mul_mat_id_t8 = find_k("bitcos_mul_mat_id_t8");
    state->kernels.bitcos_mul_mat_id_wmma = find_k("bitcos_mul_mat_id_wmma");
    state->kernels.l2_clip_f32          = find_k("l2_clip_f32");
    state->kernels.concat_2d_b32        = find_k("concat_2d_b32");
    state->kernels.msg_gate_f32         = find_k("msg_gate_f32");
    state->kernels.add_scale_f32        = find_k("add_scale_f32");
    state->kernels.cpy_transpose_f32    = find_k("cpy_transpose_f32");
    state->kernels.zaya_router_mlp_topk1_d256 = find_k("zaya_router_mlp_topk1_d256");
    state->kernels.zaya_cca_v_bs1_f32         = find_k("zaya_cca_v_bs1_f32");
    state->kernels.zaya_cca_qk_bs1_hd128      = find_k("zaya_cca_qk_bs1_hd128");
    state->kernels.zaya_svdquant_l2_se_f32    = find_k("zaya_svdquant_l2_se_f32");
    state->kernels.zaya_flute_se_gu_bs1       = find_k("zaya_flute_se_gate_up_swiglu_bs1");
    state->kernels.zaya_flute_se_dr_bs1       = find_k("zaya_flute_se_down_w_res_bs1");
    state->kernels.zaya_router_fc1_bs1        = find_k("zaya_router_fc1_bs1");
    state->kernels.zaya_router_fc2_bs1        = find_k("zaya_router_fc2_bs1");
    state->kernels.zaya_router_out_topk1_bs1  = find_k("zaya_router_out_topk1_bs1");
    state->kernels.mul_mat_qkv4_q8_0          = find_k("mul_mat_qkv4_q8_0");
    state->kernels.mul_mat_qkv4_q6_K          = find_k("mul_mat_qkv4_q6_K");
    state->kernels.zaya_gate_down_eda_f32     = find_k("zaya_gate_down_eda_f32");
    state->kernels.zaya_res_scale_rms_norm_f32 = find_k("zaya_res_scale_rms_norm_f32");
    state->kernels.inkling_sconv_bs1_f32      = find_k("inkling_sconv_bs1_f32");

    if (state->kernels.mul_mat_f32  < 0 || state->kernels.mul_mat_f16  < 0 ||
        state->kernels.mul_mat_bf16 < 0 || state->kernels.mul_mat_q8_0 < 0 ||
        state->kernels.mul_mat_q4_0 < 0 || state->kernels.bin_2d_f32   < 0 ||
        state->kernels.bin_2d_vec4_f32 < 0 || state->kernels.add_mul_sig_f32 < 0 ||
        state->kernels.scale_f32    < 0 || state->kernels.scale_strided_f32 < 0 ||
        state->kernels.unary_f32    < 0 ||
        state->kernels.glu_2d_f32   < 0 || state->kernels.rms_norm_f32 < 0 || state->kernels.layer_norm_f32 < 0 ||
        state->kernels.rms_norm_fused_f32 < 0 ||
        state->kernels.soft_max_f32 < 0 || state->kernels.cpy_2d       < 0 ||
        state->kernels.get_rows     < 0 || state->kernels.set_rows     < 0 ||
        state->kernels.mul_mat_vec4_f32     < 0 || state->kernels.mul_mat_vec4_f16     < 0 ||
        state->kernels.mul_mat_vec4_bf16    < 0 || state->kernels.mul_mat_vec4_q8_0    < 0 ||
        state->kernels.mul_mat_vec4_q4_0    < 0 || state->kernels.mul_mat_vec4_mxfp4   < 0 ||
        state->kernels.mul_mat_vec4_q4_K    < 0 ||
        state->kernels.mul_mat_vec4_q6_K    < 0 || state->kernels.mul_mat_id_vec4_f32  < 0 ||
        state->kernels.mul_mat_id_vec4_f16  < 0 || state->kernels.mul_mat_id_vec4_bf16 < 0 ||
        state->kernels.mul_mat_id_vec4_q8_0 < 0 || state->kernels.mul_mat_id_vec4_q8_0_se < 0 ||
        state->kernels.mul_mat_id_vec4_q4_0 < 0 || state->kernels.mul_mat_id_vec4_mxfp4 < 0 ||
        state->kernels.mul_mat_id_vec4_q4_K < 0 || state->kernels.mul_mat_id_vec4_q6_K < 0 ||
        state->kernels.mul_mat_tile64_f32   < 0 || state->kernels.mul_mat_tile64_f16   < 0 ||
        state->kernels.mul_mat_tile64_bf16  < 0 || state->kernels.mul_mat_tile64_q8_0  < 0 ||
        state->kernels.mul_mat_w32_f32      < 0 || state->kernels.mul_mat_w32_q8_0     < 0 ||
        state->kernels.mul_mat_w32_r8_q8_0  < 0 ||
        state->kernels.mul_mat_w32_q4_K     < 0 || state->kernels.mul_mat_w32_q4_K_r2  < 0 || state->kernels.quantize_f32_to_q8_1_fast < 0 || state->kernels.mul_mat_w32_q4_K_q8_r2 < 0 || state->kernels.mul_mat_qkv3_q4_K_q8_r2 < 0 || state->kernels.mul_mat_glu_q4_K_q8 < 0 || state->kernels.mul_mat_vec1_q4_K_q8 < 0 || state->kernels.mul_mat_id_w32_q4_K_q8_bias_se_r2 < 0 || state->kernels.mul_mat_id_glu_q8out_q4_K_bias_se < 0 || state->kernels.mul_mat_id_w32_q4_K_q8_k512_r4 < 0 || state->kernels.mul_mat_w32_q4_K_q8_r2_w1 < 0 || state->kernels.mul_mat_w32_q8_0_q8_r2_w1 < 0 || state->kernels.mul_mat_w32_q4_K_k512_r4_lds < 0 || state->kernels.mul_mat_id_glu_w32_q4_K_q8_bias_se_r2 < 0 || state->kernels.mul_mat_id_w32_q4_K_k512_r8_lds < 0 || state->kernels.hc_up_gate_mean_q4_K_q8 < 0 || state->kernels.mul_mat_qkv3_q4_K_r2 < 0 || state->kernels.mul_mat_glu_q4_K < 0 || state->kernels.mul_mat_vec1_q4_K < 0 || state->kernels.hc_up_gate_mean_q4_K < 0 || state->kernels.mul_mat_w32_q5_K     < 0 || state->kernels.mul_mat_w32_q6_K     < 0 ||
        state->kernels.mul_mat_w32_q6_K_1w  < 0 || state->kernels.mul_mat_w32_q6_K_r2  < 0 ||
        state->kernels.mul_mat_w32_q6_K_m8  < 0 || state->kernels.mul_mat_w32_q6_K_r2_m5 < 0 || state->kernels.mul_mat_w32_q6_K_r2_m3 < 0 || state->kernels.mul_mat_w32_q6_K_r4_m3 < 0 || state->kernels.mul_mat_w32_q6_K_r4_m4 < 0 || state->kernels.mul_mat_w32_q8_0_m8  < 0 ||
        state->kernels.mul_mat_w32_q8_0_r2_m5 < 0 || state->kernels.mul_mat_w32_q8_0_r2_m3 < 0 ||
        state->kernels.mul_mat_id_w32_q4_K  < 0 || state->kernels.mul_mat_id_w32_q4_K_r2 < 0 ||
        state->kernels.mul_mat_id_w32_q4_K_bias_se < 0 || state->kernels.mul_mat_id_w32_q4_K_bias_se_r2 < 0 || state->kernels.mul_mat_id_t8_q4_K_bias_se < 0 || state->kernels.mul_mat_id_t8_q4_K_bias_se_r2_m5 < 0 || state->kernels.mul_mat_id_t8_q4_K_bias_se_r4_m4 < 0 || state->kernels.mul_mat_id_glu_t8_q4_K_bias_se_m5 < 0 || state->kernels.mul_mat_id_glu_w32_q4_K < 0 ||
        state->kernels.mul_mat_small_k_f32  < 0 || state->kernels.mul_mat_small_kn_f32 < 0 ||
        state->kernels.mul_mat_id_w32_q8_0  < 0 || state->kernels.mul_mat_wmma_f32     < 0 ||
        state->kernels.mul_mat_wmma_f16     < 0 || state->kernels.mul_mat_wmma_bf16    < 0 ||
        state->kernels.mul_mat_wmma_q8_0    < 0 || state->kernels.mul_mat_wmma_q4_K    < 0 ||
        state->kernels.mul_mat_wmma_q6_K    < 0 ||
        state->kernels.mul_mat_glu_f32      < 0 || state->kernels.mul_mat_glu_q8_0     < 0 ||
        state->kernels.mul_mat_glu_q6_K     < 0 || state->kernels.mul_mat_glu_q6_K_m5  < 0 || state->kernels.mul_mat_glu_q6_K_m3  < 0 || state->kernels.mul_mat_vec1_bf16    < 0 ||
        state->kernels.mul_mat_id_glu_q8_0  < 0 || state->kernels.mul_mat_id_wsum_q8_0 < 0 ||
        state->kernels.mul_mat_vec1_q8_0    < 0 || state->kernels.mul_mat_vec1_q8_0_m5 < 0 || state->kernels.mul_mat_vec1_f32     < 0 ||
        state->kernels.mul_mat_qkv3_q6_K_r2 < 0 || state->kernels.mul_mat_qkv3_q6_K_r2_m5 < 0 || state->kernels.mul_mat_qkv3_q6_K_r2_m3 < 0 || state->kernels.mul_mat_qkv3_q6_K_r4_m3 < 0 || state->kernels.mul_mat_qkv3_q6_K_r4_m4 < 0 || state->kernels.mul_mat_id_t8_q8_0   < 0 ||
        state->kernels.mul_mat_id_t8_bf16   < 0 || state->kernels.mul_mat_id_t8_f16    < 0 ||
        state->kernels.mul_mat_w32_r1_bf16  < 0 || state->kernels.mul_mat_w32_r4_bf16  < 0 ||
        state->kernels.mul_mat_w32_bf16_r16 < 0 || state->kernels.mul_mat_w32_f16_r16  < 0 ||
        state->kernels.mul_mat_w32_r1_f16   < 0 || state->kernels.mul_mat_w32_r4_f16   < 0 ||
        state->kernels.mul_mat_id_w32_r4_bf16 < 0 || state->kernels.mul_mat_id_w32_r4_f16 < 0 ||
        state->kernels.mul_mat_id_wmma_bf16 < 0 || state->kernels.mul_mat_id_wmma_f16  < 0 ||
        state->kernels.mul_mat_id_wmma_q8_0 < 0 || state->kernels.mul_mat_id_wmma_q8_0_t32 < 0 ||
        state->kernels.mul_mat_id_w32_mxfp4 < 0 || state->kernels.mul_mat_id_wmma_mxfp4_t32 < 0 ||
        state->kernels.mul_mat_id_wmma_q4_K_t32 < 0 || state->kernels.qtip_mul_mat_r2_id_wmma < 0 ||
        state->kernels.qtip_mul_mat_r2_wmma_m64 < 0 || state->kernels.flute_lut_mul_mat_wmma_m64 < 0 ||
        state->kernels.quantize_f32_to_q8_pq128 < 0 || state->kernels.fwht128_f32_to_f32 < 0 ||
        state->kernels.mul_mat_w32_pq4_1_q8_r2 < 0 || state->kernels.mul_mat_qkv3_pq4_1_q8_r2 < 0 ||
        state->kernels.mul_mat_glu_pq4_1_q8 < 0 || state->kernels.mul_mat_vec1_pq4_1_q8 < 0 ||
        state->kernels.hc_up_gate_mean_pq4_1_q8 < 0 || state->kernels.hc_up_gate_mean_pq4_1_q8_q8out < 0 || state->kernels.mul_mat_w32_pq4_1_k512_r4_lds < 0 ||
        state->kernels.mul_mat_id_glu_w32_pq4_1_q8_bias_se_r2 < 0 || state->kernels.mul_mat_id_w32_pq4_1_k512_r8_lds < 0 ||
        state->kernels.mul_mat_id_w32_pq4_1_q8_r2 < 0 || state->kernels.mul_mat_wmma_pq4_1 < 0 ||
        state->kernels.mul_mat_id_wmma_pq4_1_t32 < 0 ||
        state->kernels.moe_plan_t32         < 0 || state->kernels.flute_lut_mul_mat_id_wmma < 0 ||
        state->kernels.cpy_transpose_f32    < 0 || state->kernels.flash_attn_w32_d128  < 0 ||
        state->kernels.flash_attn_w32_d256  < 0 || state->kernels.ssm_conv_tile16_f32  < 0 ||
        state->kernels.flash_attn_splitk_d256 < 0 || state->kernels.flash_attn_splitk_reduce < 0 ||
        state->kernels.zaya_router_mlp_topk1_d256 < 0 || state->kernels.zaya_cca_v_bs1_f32 < 0 ||
        state->kernels.zaya_cca_qk_bs1_hd128 < 0 || state->kernels.zaya_svdquant_l2_se_f32 < 0 ||
        state->kernels.zaya_flute_se_gu_bs1  < 0 || state->kernels.zaya_flute_se_dr_bs1  < 0 ||
        state->kernels.zaya_router_fc1_bs1   < 0 || state->kernels.zaya_router_fc2_bs1   < 0 ||
        state->kernels.zaya_router_out_topk1_bs1 < 0 || state->kernels.mul_mat_qkv4_q8_0 < 0 ||
        state->kernels.mul_mat_qkv4_q6_K    < 0 || state->kernels.inkling_sconv_bs1_f32 < 0 ||
        state->kernels.zaya_gate_down_eda_f32 < 0 || state->kernels.zaya_res_scale_rms_norm_f32 < 0 ||
        state->kernels.gdn_gate_f32         < 0 ||
        state->kernels.rope_f32             < 0 || state->kernels.diag_mask_inf_f32    < 0 ||
        state->kernels.l2_norm_f32          < 0 || state->kernels.sum_rows_f32         < 0 || state->kernels.argmax_f32           < 0 ||
        state->kernels.clamp_f32            < 0 || state->kernels.ssm_conv_f32         < 0 ||
        state->kernels.repeat_2d            < 0 || state->kernels.pad_2d_f32           < 0 ||
        state->kernels.add_id_f32           < 0 || state->kernels.dsv4_moe_wsum_f32    < 0 ||
        state->kernels.fill_f32             < 0 || state->kernels.fill_b16             < 0 ||
        state->kernels.arange_f32           < 0 || state->kernels.dsv4_hc_pre_f32      < 0 ||
        state->kernels.dsv4_hc_post_f32     < 0 || state->kernels.lightning_indexer_f32 < 0 ||
        state->kernels.top_k_mask_scatter   < 0 || state->kernels.cumsum_f32           < 0 ||
        state->kernels.tri_f32              < 0 || state->kernels.diag_f32             < 0 ||
        state->kernels.solve_tri_f32        < 0 || state->kernels.argsort_f32          < 0 ||
        state->kernels.kda_conv_f32         < 0 || state->kernels.kda_step_f32         < 0 ||
        state->kernels.gated_delta_net_f32  < 0 ||
        state->kernels.topk_moe_f32         < 0 || state->kernels.hc_combine_f32       < 0 ||
        state->kernels.hc_combine_rms_norm_f32 < 0 ||
        state->kernels.hc_combine_rms_norm_1wg_f32 < 0 ||
        state->kernels.dsv4_moe_wsum_add_mul_sig_f32 < 0 ||
        state->kernels.moe_wsum_shexp_hc_combine_rms_norm_f32 < 0 ||
        state->kernels.rms_norm_mul_sig_d128_f32 < 0 ||
        state->kernels.hc_gate_mean_f32     < 0 || state->kernels.hc_up_gate_mean_q8_0 < 0 ||
        state->kernels.hc_up_gate_mean_q8_0_m3 < 0 || state->kernels.hc_up_gate_mean_q8_0_m4 < 0 ||
        state->kernels.flash_attn_ext_f32   < 0 || state->kernels.qtip_mul_mat_r4      < 0 ||
        state->kernels.qtip_mul_mat_r2      < 0 || state->kernels.qtip_mul_mat_r4_t8   < 0 ||
        state->kernels.qtip_mul_mat_r2_t8   < 0 || state->kernels.qtip_mul_mat_r4_id_t8 < 0 ||
        state->kernels.qtip_mul_mat_r2_id_t8 < 0 || state->kernels.flute_lut_mul_mat    < 0 ||
        state->kernels.flute_lut_mul_mat_t8 < 0 || state->kernels.flute_lut_mul_mat_id_t8 < 0 ||
        state->kernels.svdquant_l2_f32      < 0 || state->kernels.sparse_csr_mul_mat   < 0 ||
        state->kernels.super_expert_route   < 0 || state->kernels.super_expert_blend_f32 < 0 ||
        state->kernels.zaya_res_scale_f32   < 0 || state->kernels.moe_plan_t8          < 0 ||
        state->kernels.moe_plan_t16         < 0 || state->kernels.bitcos_mul_mat_f32   < 0 ||
        state->kernels.bitcos_mul_mat_id_t8 < 0 || state->kernels.bitcos_mul_mat_id_wmma < 0 ||
        state->kernels.l2_clip_f32          < 0 || state->kernels.concat_2d_b32        < 0 ||
        state->kernels.msg_gate_f32         < 0 || state->kernels.add_scale_f32        < 0) {
        kiln_gpu_code_object_free(state->code_obj);
        state->code_obj = nullptr;
        kiln_hetero_close(state->hetero);
        state->hetero = nullptr;
        state->gpu = nullptr;
        state->npu = nullptr;
        return false;
    }

    char desc_buf[256];
    if (state->has_npu) {
        std::snprintf(desc_buf, sizeof(desc_buf),
                      "kiln %s (%u CUs, PCI %04x:%04x) + XDNA NPU (%ux%u)",
                      state->target_name.c_str(), state->gpu_id.compute_units,
                      state->gpu_id.pci_vendor_id, state->gpu_id.pci_device_id,
                      state->npu_id.aie_cols, state->npu_id.aie_rows);
    } else {
        std::snprintf(desc_buf, sizeof(desc_buf),
                      "kiln %s (%u CUs, PCI %04x:%04x)",
                      state->target_name.c_str(), state->gpu_id.compute_units,
                      state->gpu_id.pci_vendor_id, state->gpu_id.pci_device_id);
    }
    state->dev_desc = desc_buf;
    state->available = true;

    size_t n_kernels_asm = 0;
    for (size_t p = 0; (p = asm_src.find("\n.kernel ", p)) != std::string::npos; p += 9) {
        ++n_kernels_asm;
    }
    GGML_LOG_INFO("KILN: initialized %s (%zu %s kernels assembled in-memory, %zu bytes)\n",
                  state->dev_desc.c_str(), n_kernels_asm, state->is_gfx12 ? "GFX12" : "GFX11", co_size);
    return true;
}

static kiln_device_state * get_device_state() {
    static kiln_device_state state;
    std::lock_guard<std::mutex> lock(state.mutex);
    init_device_state_locked(&state);
    return &state;
}

static void clear_captured_graphs_locked(kiln_device_state * state) {
    if (!state) return;
    for (int g = 0; g < kiln_device_state::MAX_CAPTURED_GRAPHS; ++g) {
        if (state->captured_graphs[g].graph) {
            kiln_gpu_graph_destroy(state->captured_graphs[g].graph);
            state->captured_graphs[g].graph = nullptr;
        }
        state->captured_graphs[g].n_nodes = 0;
        state->captured_graphs[g].hash = 0;
        state->captured_graphs[g].hash2 = 0;
    }
    state->buf_alloc_gen++;
}

static void ensure_idle_locked(kiln_device_state * state) {
    if (state && state->gpu && state->pending_async) {
        static const bool collect_stats = (std::getenv("GGML_KILN_STATS") != nullptr);
        std::chrono::steady_clock::time_point wt0;
        if (collect_stats) wt0 = std::chrono::steady_clock::now();
        int rc = kiln_gpu_wait_idle(state->gpu, KILN_WAIT_TIMEOUT_MS);
        if (collect_stats) {
            state->prof_gpu_wait_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wt0).count());
        }
        if (rc != 0) {
            GGML_LOG_ERROR("KILN: kiln_gpu_wait_idle failed (rc=%d)\n", rc);
        }
        state->pending_async = false;
        state->dirty_ranges.clear();
        state->read_ranges.clear();
    }
}

static void ensure_idle(kiln_device_state * state) {
    if (!state) {
        return;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    ensure_idle_locked(state);
}

// ============================================================================
// Buffer & buffer-type helpers
// ============================================================================

static ggml_backend_buffer_t get_tensor_buffer(const struct ggml_tensor * t) {
    return t->view_src ? t->view_src->buffer : t->buffer;
}

static bool is_kiln_buft(ggml_backend_buffer_type_t buft);

static bool resolve_tensor_va(const struct ggml_tensor * t,
                              uint64_t & out_va,
                              kiln_gpu_buffer *& out_bo) {
    if (!t || !t->data) {
        return false;
    }
    ggml_backend_buffer_t buf = get_tensor_buffer(t);
    if (!buf || !is_kiln_buft(buf->buft)) {
        return false;
    }
    auto * bctx = static_cast<kiln_buffer_context *>(buf->context);
    if (!bctx || !bctx->host_base || !bctx->gpu_bo) {
        return false;
    }
    const auto * ptr  = static_cast<const uint8_t *>(t->data);
    const auto * base = static_cast<const uint8_t *>(bctx->host_base);
    if (ptr < base) {
        return false;
    }
    const uint64_t offset = static_cast<uint64_t>(ptr - base);
    if (offset > bctx->alloc_sz) {
        return false;
    }
    out_va = bctx->gpu_va + offset;
    out_bo = bctx->gpu_bo;
    return true;
}

static const char * ggml_backend_kiln_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return "KILN0";
}

static void ggml_backend_kiln_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * bctx = static_cast<kiln_buffer_context *>(buffer->context);
    if (bctx) {
        if (bctx->state) {
            std::lock_guard<std::mutex> lock(bctx->state->mutex);
            ensure_idle_locked(bctx->state);
            clear_captured_graphs_locked(bctx->state);
        }
        if (bctx->hbuf) {
            kiln_hetero_buffer_free(bctx->hbuf);
        }
        delete bctx;
    }
}

static void * ggml_backend_kiln_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto * bctx = static_cast<kiln_buffer_context *>(buffer->context);
    return bctx ? bctx->host_base : nullptr;
}

static void ggml_backend_kiln_buffer_memset_tensor(ggml_backend_buffer_t buffer,
                                                     struct ggml_tensor * tensor,
                                                     uint8_t value,
                                                     size_t offset,
                                                     size_t size) {
    auto * bctx = static_cast<kiln_buffer_context *>(buffer->context);
    ensure_idle(bctx->state);
    std::memset(static_cast<uint8_t *>(tensor->data) + offset, value, size);
}

static void ggml_backend_kiln_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                  struct ggml_tensor * tensor,
                                                  const void * data,
                                                  size_t offset,
                                                  size_t size) {
    auto * bctx = static_cast<kiln_buffer_context *>(buffer->context);
    ensure_idle(bctx->state);
    static const bool collect_stats = (std::getenv("GGML_KILN_STATS") != nullptr);
    std::chrono::steady_clock::time_point t0;
    if (collect_stats) t0 = std::chrono::steady_clock::now();
    std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
    if (collect_stats && bctx->state) {
        bctx->state->prof_set_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        bctx->state->prof_set_calls++;
        bctx->state->prof_set_bytes += size;
    }
}

static void ggml_backend_kiln_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                  const struct ggml_tensor * tensor,
                                                  void * data,
                                                  size_t offset,
                                                  size_t size) {
    auto * bctx = static_cast<kiln_buffer_context *>(buffer->context);
    kiln_device_state * state = bctx->state;
    static const bool collect_stats = (std::getenv("GGML_KILN_STATS") != nullptr);
    if (!state) {
        std::memcpy(data, static_cast<const uint8_t *>(tensor->data) + offset, size);
        return;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    ensure_idle_locked(state);
    std::chrono::steady_clock::time_point t0;
    if (collect_stats) t0 = std::chrono::steady_clock::now();

    bool copied = false;
    // Discrete VRAM is BAR-mapped Write-Combining (WC): CPU memcpy reads stall at ~50 MB/s.
    // Stage reads >= 4 KiB through a cached GTT buffer via hardware SDMA DMA (~25+ GB/s).
    if (!state->is_igpu && size >= 4096u && state->gpu && bctx->gpu_bo && bctx->host_base) {
        const auto * ptr  = static_cast<const uint8_t *>(tensor->data);
        const auto * base = static_cast<const uint8_t *>(bctx->host_base);
        if (ptr >= base) {
            const uint64_t src_off = static_cast<uint64_t>(ptr - base) + static_cast<uint64_t>(offset);
            if (src_off <= bctx->alloc_sz && size <= bctx->alloc_sz - src_off) {
                if (!state->readback_bo) {
                    const size_t rb_sz = 4ull * 1024ull * 1024ull;
                    kiln_gpu_buffer * rb = nullptr;
                    void * rmap = nullptr;
                    if (kiln_gpu_buffer_alloc(state->gpu, rb_sz, KILN_GPU_HEAP_GTT, &rb) == 0 && rb) {
                        if (kiln_gpu_buffer_map(rb, &rmap) == 0 && rmap) {
                            state->readback_bo  = rb;
                            state->readback_map = rmap;
                            state->readback_sz  = rb_sz;
                        } else {
                            kiln_gpu_buffer_free(rb);
                        }
                    }
                }
                if (state->readback_bo && state->readback_map && state->readback_sz > 0) {
                    auto * dst_p = static_cast<uint8_t *>(data);
                    size_t done = 0;
                    copied = true;
                    while (done < size) {
                        const size_t chunk = std::min<size_t>(size - done, state->readback_sz);
                        if (kiln_gpu_copy(state->gpu, state->readback_bo, 0u,
                                          bctx->gpu_bo, src_off + done, chunk) != 0) {
                            std::memcpy(dst_p + done, ptr + offset + done, size - done);
                            break;
                        }
                        std::memcpy(dst_p + done, state->readback_map, chunk);
                        done += chunk;
                    }
                }
            }
        }
    }
    if (!copied) {
        std::memcpy(data, static_cast<const uint8_t *>(tensor->data) + offset, size);
    }
    if (collect_stats) {
        state->prof_get_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        state->prof_get_calls++;
        state->prof_get_bytes += size;
    }
}

static bool ggml_backend_kiln_buffer_cpy_tensor(ggml_backend_buffer_t buffer,
                                                  const struct ggml_tensor * src,
                                                  struct ggml_tensor * dst) {
    auto * bctx = static_cast<kiln_buffer_context *>(buffer->context);
    ggml_backend_buffer_t src_buf = get_tensor_buffer(src);
    if (!src_buf) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(src);
    if (is_kiln_buft(src_buf->buft)) {
        auto * src_bctx = static_cast<kiln_buffer_context *>(src_buf->context);
        kiln_device_state * state = bctx->state;
        if (state && src_bctx && src_bctx->state == state && !state->is_igpu && nbytes >= 4096u &&
            state->gpu && src_bctx->gpu_bo && bctx->gpu_bo && src_bctx->host_base && bctx->host_base) {
            const auto * sptr  = static_cast<const uint8_t *>(src->data);
            const auto * sbase = static_cast<const uint8_t *>(src_bctx->host_base);
            const auto * dptr  = static_cast<const uint8_t *>(dst->data);
            const auto * dbase = static_cast<const uint8_t *>(bctx->host_base);
            if (sptr >= sbase && dptr >= dbase) {
                const uint64_t soff = static_cast<uint64_t>(sptr - sbase);
                const uint64_t doff = static_cast<uint64_t>(dptr - dbase);
                const bool overlap = (src_bctx->gpu_bo == bctx->gpu_bo) &&
                                     (soff < doff + nbytes) && (doff < soff + nbytes);
                if (!overlap && soff + nbytes <= src_bctx->alloc_sz && doff + nbytes <= bctx->alloc_sz) {
                    std::lock_guard<std::mutex> lock(state->mutex);
                    ensure_idle_locked(state);
                    if (kiln_gpu_copy(state->gpu, bctx->gpu_bo, doff, src_bctx->gpu_bo, soff, nbytes) == 0) {
                        return true;
                    }
                }
            }
        }
        ensure_idle(bctx->state);
        std::memcpy(dst->data, src->data, nbytes);
        return true;
    }
    if (ggml_backend_buffer_is_host(src_buf)) {
        ensure_idle(bctx->state);
        std::memcpy(dst->data, src->data, nbytes);
        return true;
    }
    return false;
}

static void ggml_backend_kiln_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * bctx = static_cast<kiln_buffer_context *>(buffer->context);
    ensure_idle(bctx->state);
    if (bctx->host_base && buffer->size > 0) {
        std::memset(bctx->host_base, value, buffer->size);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_kiln_buffer_i = {
    /* .free_buffer   = */ ggml_backend_kiln_buffer_free_buffer,
    /* .get_base      = */ ggml_backend_kiln_buffer_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ ggml_backend_kiln_buffer_memset_tensor,
    /* .set_tensor    = */ ggml_backend_kiln_buffer_set_tensor,
    /* .get_tensor    = */ ggml_backend_kiln_buffer_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ ggml_backend_kiln_buffer_cpy_tensor,
    /* .clear         = */ ggml_backend_kiln_buffer_clear,
    /* .reset         = */ NULL,
    /* .set_tensor_n  = */ NULL,
    /* .get_tensor_n  = */ NULL,
    /* .cpy_tensor_n  = */ NULL,
};

static ggml_backend_buffer_t ggml_backend_kiln_buffer_type_alloc_buffer(
        ggml_backend_buffer_type_t buft, size_t size) {
    auto * state = static_cast<kiln_device_state *>(buft->context);
    if (!state || !state->available || !state->hetero) {
        return nullptr;
    }

    const size_t req_size = std::max<size_t>(size, 4096u);
    kiln_hetero_buffer * hbuf = nullptr;
    bool is_shared = false;

    // Default to GPU-only GTT buffers to avoid unnecessary DMA-BUF export/NPU import overhead
    // on every activation/KV allocation. Set GGML_KILN_NPU_SHARED_BUFFERS=1 to enable zero-copy
    // CPU+GPU+NPU shared DMA-BUF for buffers <= 256 MiB.
    const bool try_shared = state->has_npu &&
                            (std::getenv("GGML_KILN_NPU_SHARED_BUFFERS") != nullptr) &&
                            (req_size <= (256ull * 1024ull * 1024ull));

    int rc = -1;
    if (try_shared) {
        rc = kiln_hetero_buffer_alloc(state->hetero, req_size, KILN_HETERO_BUF_SHARED, &hbuf);
        if (rc == 0 && hbuf) {
            is_shared = true;
        }
    }
    if (rc != 0 || !hbuf) {
        rc = kiln_hetero_buffer_alloc(state->hetero, req_size, KILN_HETERO_BUF_GPU_ONLY, &hbuf);
    }
    if (rc != 0 || !hbuf) {
        GGML_LOG_ERROR("KILN: failed to allocate %zu bytes (rc=%d)\n", req_size, rc);
        return nullptr;
    }

    auto * bctx = new kiln_buffer_context();
    bctx->state     = state;
    bctx->hbuf      = hbuf;
    bctx->host_base = kiln_hetero_buffer_host(hbuf);
    bctx->gpu_bo    = kiln_hetero_buffer_gpu(hbuf);
    bctx->gpu_va    = kiln_hetero_buffer_gpu_address(hbuf);
    bctx->npu_va    = kiln_hetero_buffer_npu_address(hbuf);
    bctx->alloc_sz  = req_size;
    bctx->shared    = is_shared;

    return ggml_backend_buffer_init(buft, ggml_backend_kiln_buffer_i, bctx, size);
}

static size_t ggml_backend_kiln_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 256;
}

static size_t ggml_backend_kiln_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    auto * state = static_cast<kiln_device_state *>(buft->context);
    if (state && state->gpu) {
        struct kiln_gpu_memory mem = {};
        if (kiln_gpu_get_memory(state->gpu, &mem) == 0 && mem.gtt_total > 0) {
            // Allow single buffers up to half of total GTT (capped at 4 GiB to stay safe with DRM).
            return static_cast<size_t>(std::min<uint64_t>(mem.gtt_total / 2u, 4ull * 1024ull * 1024ull * 1024ull));
        }
    }
    return 2ull * 1024ull * 1024ull * 1024ull;
}

static bool ggml_backend_kiln_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return false;
}

static const struct ggml_backend_buffer_type_i ggml_backend_kiln_buffer_type_i = {
    /* .get_name         = */ ggml_backend_kiln_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_kiln_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ NULL,
    /* .get_alignment    = */ ggml_backend_kiln_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_kiln_buffer_type_get_max_size,
    /* .get_alloc_size   = */ NULL,
    /* .get_alloc_size_n = */ NULL,
    /* .is_host          = */ ggml_backend_kiln_buffer_type_is_host,
};

static bool is_kiln_buft(ggml_backend_buffer_type_t buft) {
    return buft != nullptr &&
           buft->iface.get_name == ggml_backend_kiln_buffer_type_get_name;
}

// ============================================================================
// Op support queries & kernel dispatch helpers
// ============================================================================

static int map_unary_op(enum ggml_unary_op uop) {
    switch (uop) {
        case GGML_UNARY_OP_ABS:        return 0;
        case GGML_UNARY_OP_NEG:        return 1;
        case GGML_UNARY_OP_RELU:       return 2;
        case GGML_UNARY_OP_EXP:        return 5;
        case GGML_UNARY_OP_SILU:       return 6;
        case GGML_UNARY_OP_SIGMOID:    return 7;
        case GGML_UNARY_OP_TANH:       return 8;
        case GGML_UNARY_OP_GELU:       return 9;
        case GGML_UNARY_OP_GELU_QUICK: return 10;
        case GGML_UNARY_OP_SOFTPLUS:   return 11;
        case GGML_UNARY_OP_GELU_ERF:   return 12;
        case GGML_UNARY_OP_SGN:        return 13;
        case GGML_UNARY_OP_STEP:       return 14;
        case GGML_UNARY_OP_EXPM1:      return 15;
        default:                       return -1;
    }
}

static int map_glu_op(enum ggml_glu_op gop) {
    switch (gop) {
        case GGML_GLU_OP_SWIGLU:      return 0;
        case GGML_GLU_OP_REGLU:       return 1;
        case GGML_GLU_OP_GEGLU:       return 2;
        case GGML_GLU_OP_GEGLU_QUICK: return 3;
        default:                      return -1;
    }
}

static int map_cpy_mode(enum ggml_type src_type, enum ggml_type dst_type) {
    if (src_type == GGML_TYPE_F32  && dst_type == GGML_TYPE_F32)  return 0;
    if (src_type == GGML_TYPE_F32  && dst_type == GGML_TYPE_F16)  return 1;
    if (src_type == GGML_TYPE_F16  && dst_type == GGML_TYPE_F32)  return 2;
    if (src_type == GGML_TYPE_F32  && dst_type == GGML_TYPE_BF16) return 3;
    if (src_type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32)  return 4;
    if (src_type == GGML_TYPE_F16  && dst_type == GGML_TYPE_F16)  return 5;
    if (src_type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) return 5;
    if (src_type == GGML_TYPE_I32  && dst_type == GGML_TYPE_I32)  return 0;
    if (src_type == GGML_TYPE_I32  && dst_type == GGML_TYPE_F32)  return 6;
    if (src_type == GGML_TYPE_F32  && dst_type == GGML_TYPE_I32)  return 7;
    return -1;
}

static int map_get_rows_type(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:    return 0;
        case GGML_TYPE_I32:    return 0;
        case GGML_TYPE_F16:    return 1;
        case GGML_TYPE_BF16:   return 2;
        case GGML_TYPE_Q8_0:   return 3;
        case GGML_TYPE_Q4_0:   return 4;
        case GGML_TYPE_IQ4_NL: return 5;
        case GGML_TYPE_Q4_K:   return 6;
        default:               return -1;
    }
}

static int map_set_rows_type(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:  return 0;
        case GGML_TYPE_F16:  return 1;
        case GGML_TYPE_BF16: return 2;
        default:             return -1;
    }
}

static bool fits_u32(int64_t v) {
    return v >= 0 && v <= static_cast<int64_t>(UINT32_MAX);
}

static bool fits_g12_yz(int64_t v, bool is_gfx12) {
    // On GFX12 (RDNA4), 3D kernels pack workgroup_id.y (bits 15:0) and workgroup_id.z (bits 31:16)
    // into a single 32-bit architected SGPR (ttmp7), limiting each axis to 65535 workgroups.
    return is_gfx12 ? (v >= 0 && v <= 65535) : fits_u32(v);
}

static bool fits_u32_size(size_t v) {
    return v <= static_cast<size_t>(UINT32_MAX);
}

static bool kiln_supports_op_impl(const struct ggml_tensor * op, bool is_gfx12 = false) {
    if (!op) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (!src0 || !src1) return false;
            if (op->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32) return false;
            switch (src0->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_BF16:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_MXFP4:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_PQ4_1:
                    break;
                default:
                    return false;
            }
            if (src0->nb[0] != ggml_type_size(src0->type) ||
                src1->nb[0] != sizeof(float) ||
                op->nb[0]   != sizeof(float)) {
                return false;
            }
            if ((src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_MXFP4) &&
                (src0->ne[0] % 32 != 0)) {
                return false;
            }
            if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K) &&
                (src0->ne[0] % 256 != 0)) {
                return false;
            }
            if (src0->type == GGML_TYPE_PQ4_1 && (src0->ne[0] % 128 != 0)) {
                return false;
            }
            if (src0->ne[0] != src1->ne[0] || src0->ne[1] != op->ne[0] || src1->ne[1] != op->ne[1]) {
                return false;
            }
            if (src0->ne[2] <= 0 || src0->ne[3] <= 0 ||
                (src1->ne[2] % src0->ne[2] != 0) || (src1->ne[3] % src0->ne[3] != 0)) {
                return false;
            }
            return fits_u32(src0->ne[0]) && fits_u32(src0->ne[1]) &&
                   fits_g12_yz(src1->ne[1], is_gfx12) && fits_g12_yz(src1->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(src1->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_MUL_MAT_ID: {
            const struct ggml_tensor * src0 = op->src[0]; // [K, N, n_expert, 1]
            const struct ggml_tensor * src1 = op->src[1]; // [K, n_x, n_tok, 1]
            const struct ggml_tensor * ids  = op->src[2]; // [n_used, n_tok, 1, 1]
            if (!src0 || !src1 || !ids) return false;
            if (op->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
                return false;
            }
            switch (src0->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_BF16:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_MXFP4:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_PQ4_1:
                    break;
                default:
                    return false;
            }
            if (src0->nb[0] != ggml_type_size(src0->type) ||
                src1->nb[0] != sizeof(float) ||
                op->nb[0]   != sizeof(float)) {
                return false;
            }
            if ((src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_MXFP4) &&
                (src0->ne[0] % 32 != 0)) {
                return false;
            }
            if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) &&
                (src0->ne[0] % 256 != 0)) {
                return false;
            }
            if (src0->type == GGML_TYPE_PQ4_1 && (src0->ne[0] % 128 != 0)) {
                return false;
            }
            if (src1->ne[1] != 1 && src1->ne[1] != op->ne[1]) {
                return false;
            }
            return fits_u32(src0->ne[0]) && fits_u32(src0->ne[1]) && fits_u32(src0->ne[2]) &&
                   fits_g12_yz(op->ne[1], is_gfx12) && fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(src0->nb[2]) &&
                   fits_u32_size(src1->nb[1]) && fits_u32_size(src1->nb[2]) &&
                   fits_u32_size(ids->nb[0])  && fits_u32_size(ids->nb[1]) &&
                   fits_u32_size(op->nb[1])   && fits_u32_size(op->nb[2]);
        }

        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
                return false;
            }
            if (src0->ne[0] != op->ne[0] || src0->ne[1] != op->ne[1] ||
                src0->ne[2] != op->ne[2] || src0->ne[3] != op->ne[3]) {
                return false;
            }
            if ((src1->ne[0] != op->ne[0] && src1->ne[0] != 1) ||
                (src1->ne[1] != op->ne[1] && src1->ne[1] != 1)) {
                return false;
            }
            if (src1->ne[2] <= 0 || src1->ne[3] <= 0 ||
                (op->ne[2] % src1->ne[2] != 0) || (op->ne[3] % src1->ne[3] != 0)) {
                return false;
            }
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) &&
                   fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[0]) && fits_u32_size(src0->nb[1]) &&
                   fits_u32_size(src1->nb[0]) && fits_u32_size(src1->nb[1]) &&
                   fits_u32_size(op->nb[0])   && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_SCALE: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
                return fits_u32(ggml_nelements(op));
            }
            if (!ggml_are_same_shape(src0, op)) return false;
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) &&
                   fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[0]) && fits_u32_size(src0->nb[1]) &&
                   fits_u32_size(op->nb[0])   && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_UNARY: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (op->op == GGML_OP_UNARY && map_unary_op(ggml_get_unary_op(op)) < 0) return false;
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
                return fits_u32(ggml_nelements(op));
            }
            if (!ggml_are_same_shape(src0, op)) return false;
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) &&
                   fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[0]) && fits_u32_size(src0->nb[1]) &&
                   fits_u32_size(op->nb[0])   && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_GLU: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (map_glu_op(ggml_get_glu_op(op)) < 0) return false;
            if (src1) {
                if (src1->type != GGML_TYPE_F32 || src1->nb[0] != sizeof(float)) return false;
                if (!fits_u32_size(src1->nb[1])) return false;
            }
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) &&
                   fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) &&
                   fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_SOFT_MAX: {
            const struct ggml_tensor * src0  = op->src[0];
            const struct ggml_tensor * mask  = op->src[1];
            const struct ggml_tensor * sinks = op->src[2];
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            const float max_bias = ggml_get_op_params_f32(op, 1);
            if (max_bias != 0.0f) return false; // ALiBi not supported in kernel
            if (mask) {
                if (mask->type != GGML_TYPE_F32 && mask->type != GGML_TYPE_F16) return false;
                if (mask->nb[0] != ggml_type_size(mask->type)) return false;
                if (mask->ne[0] != src0->ne[0]) return false;
                if (mask->ne[1] != 1 && mask->ne[1] < src0->ne[1]) return false;
                if (mask->ne[2] <= 0 || mask->ne[3] <= 0) return false;
                if (!fits_u32_size(mask->nb[1])) return false;
            }
            if (sinks) {
                if (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks)) return false;
                if (sinks->ne[0] != op->ne[2]) return false;
            }
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) &&
                   fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0) return false;
            if (map_cpy_mode(src0->type, op->type) < 0) return false;
            const bool same_shape = ggml_are_same_shape(src0, op);
            if (same_shape) {
                return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) &&
                       fits_g12_yz(op->ne[2], is_gfx12) &&
                       fits_u32_size(src0->nb[0]) && fits_u32_size(src0->nb[1]) &&
                       fits_u32_size(op->nb[0])   && fits_u32_size(op->nb[1]);
            }
            // Different shapes with equal element count:
            // When dst is contiguous (always true for CONT, and common for CPY), we can
            // iterate src0's 4D slices directly into flat contiguous dst!
            if (ggml_is_contiguous(op)) {
                return fits_u32(src0->ne[0]) && fits_g12_yz(src0->ne[1], is_gfx12) &&
                       fits_g12_yz(src0->ne[2], is_gfx12) &&
                       fits_u32_size(src0->nb[0]) && fits_u32_size(src0->nb[1]) &&
                       fits_u32(src0->ne[0] * ggml_type_size(op->type));
            }
            // 3D [ne0, ne1, ne2, 1] -> 2D row-strided [ne0*ne1, ne2, 1, 1]
            // (e.g. Inkling2 build_conv_state_store when n_seqs > 1).
            if (src0->ne[3] == 1 && op->ne[2] == 1 && op->ne[3] == 1 &&
                op->ne[0] == src0->ne[0] * src0->ne[1] && op->ne[1] == src0->ne[2] &&
                op->nb[0] == ggml_type_size(op->type)) {
                return fits_u32(src0->ne[0]) && fits_g12_yz(src0->ne[1], is_gfx12) &&
                       fits_g12_yz(src0->ne[2], is_gfx12) &&
                       fits_u32_size(src0->nb[0]) && fits_u32_size(src0->nb[1]) &&
                       fits_u32_size(src0->nb[2]) && fits_u32_size(op->nb[1]) &&
                       fits_u32(src0->ne[0] * ggml_type_size(op->type));
            }
            return false;
        }

        case GGML_OP_GET_ROWS: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (!src0 || !src1) return false;
            const bool f32_out = (op->type == GGML_TYPE_F32 && src0->type != GGML_TYPE_I32);
            const bool i32_out = (op->type == GGML_TYPE_I32 && src0->type == GGML_TYPE_I32);
            if ((!f32_out && !i32_out) || src1->type != GGML_TYPE_I32) return false;
            if (map_get_rows_type(src0->type) < 0) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            if ((src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0) &&
                (src0->ne[0] % 32 != 0)) {
                return false;
            }
            if (src0->ne[2] <= 0 || src0->ne[3] <= 0) return false;
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) &&
                   fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(src1->nb[0]) &&
                   fits_u32_size(op->nb[1]);
        }

        case GGML_OP_SET_ROWS: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32) return false;
            if (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) return false;
            if (map_set_rows_type(op->type) < 0) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != ggml_type_size(op->type)) return false;
            if (src1->ne[1] <= 0 || src1->ne[2] <= 0) return false;
            return fits_u32(src0->ne[0]) && fits_u32(src0->ne[1]) &&
                   fits_g12_yz(src0->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(src1->nb[0]) &&
                   fits_u32_size(op->nb[1]);
        }

        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * pos  = op->src[1];
            const struct ggml_tensor * ff   = op->src[2];
            if (!src0 || !pos) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || pos->type != GGML_TYPE_I32) {
                return false;
            }
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (ff && (ff->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff))) return false;
            const int32_t n_dims = ggml_get_op_params_i32(op, 1);
            const int32_t mode   = ggml_get_op_params_i32(op, 2);
            const int32_t n_offs = ggml_get_op_params_i32(op, 15);
            if (mode != 0 && mode != GGML_ROPE_TYPE_NEOX &&
                mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
                return false;
            }
            if ((mode & GGML_ROPE_TYPE_MROPE) != 0) {
                int32_t sec[4] = { 0, 0, 0, 0 };
                std::memcpy(sec, op->op_params + 11, sizeof(sec));
                if (sec[0] + sec[1] + sec[2] + sec[3] <= 0) return false;
            }
            if (n_dims <= 0 || (n_dims & 1) != 0 || (op->ne[0] & 1) != 0 ||
                n_offs < 0 || (n_offs & 1) != 0 || n_offs + n_dims > op->ne[0]) {
                return false;
            }
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) && fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(src0->nb[2]) &&
                   fits_u32_size(op->nb[1])   && fits_u32_size(op->nb[2]);
        }

        case GGML_OP_L2_NORM: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) && fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            return fits_u32(src0->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) && fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_ARGMAX: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(int32_t)) return false;
            if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
            return src0->ne[0] > 0 && fits_u32(src0->ne[0]) && fits_g12_yz(src0->ne[1], is_gfx12) &&
                   fits_u32_size(src0->nb[1]);
        }

        case GGML_OP_CLAMP: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) return false;
            return fits_u32(ggml_nelements(op));
        }

        case GGML_OP_SSM_CONV: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
                return false;
            }
            if (src0->nb[0] != sizeof(float) || src1->nb[0] != ggml_type_size(src1->type) ||
                op->nb[0] != sizeof(float)) {
                return false;
            }
            return fits_u32(src1->ne[0]) && fits_u32(src0->ne[1]) &&
                   fits_g12_yz(op->ne[1], is_gfx12) && fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(src0->nb[2]) &&
                   fits_u32_size(src1->nb[1]) && fits_u32_size(op->nb[1]) &&
                   fits_u32_size(op->nb[2]);
        }

        case GGML_OP_CONCAT: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            if (!src0 || !src1) return false;
            if (src0->type != op->type || src1->type != op->type) return false;
            if (map_cpy_mode(src0->type, op->type) < 0) return false;
            const int32_t dim = ggml_get_op_params_i32(op, 0);
            if (dim < 0 || dim > 3) return false;
            return fits_u32(src0->ne[0]) && fits_u32(src1->ne[0]) &&
                   fits_g12_yz(src0->ne[1], is_gfx12) && fits_g12_yz(src1->ne[1], is_gfx12) &&
                   fits_g12_yz(op->ne[1], is_gfx12) && fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[0]) && fits_u32_size(src0->nb[1]) &&
                   fits_u32_size(src1->nb[0]) && fits_u32_size(src1->nb[1]) &&
                   fits_u32_size(op->nb[0])   && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_REPEAT: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0) return false;
            if (src0->type != op->type) return false;
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_I32 &&
                op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_BF16) {
                return false;
            }
            if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 || src0->ne[3] <= 0) {
                return false;
            }
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) &&
                   fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32(src0->ne[0]) && fits_u32(src0->ne[1]) &&
                   fits_u32_size(src0->nb[0]) && fits_u32_size(src0->nb[1]) &&
                   fits_u32_size(op->nb[0])   && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_PAD: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (ggml_get_op_params_i32(op, 8) != 0) return false; // circular pad unsupported
            const int32_t lp0 = ggml_get_op_params_i32(op, 0);
            const int32_t lp1 = ggml_get_op_params_i32(op, 2);
            const int32_t lp2 = ggml_get_op_params_i32(op, 4);
            const int32_t lp3 = ggml_get_op_params_i32(op, 6);
            if (lp0 < 0 || lp1 < 0 || lp2 < 0 || lp3 < 0) return false;
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) &&
                   fits_u32(src0->ne[0]) && fits_g12_yz(src0->ne[1], is_gfx12) &&
                   fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_ADD_ID: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const struct ggml_tensor * ids  = op->src[2];
            if (!src0 || !src1 || !ids) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
                op->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
                return false;
            }
            if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
                return false;
            }
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) &&
                   fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(src0->nb[2]) &&
                   fits_u32_size(src1->nb[1]) && fits_u32_size(ids->nb[0]) &&
                   fits_u32_size(ids->nb[1])  && fits_u32_size(op->nb[1]) &&
                   fits_u32_size(op->nb[2]);
        }

        case GGML_OP_DSV4_MOE_WSUM: {
            const struct ggml_tensor * x = op->src[0];
            const struct ggml_tensor * w = op->src[1];
            if (!x || !w) return false;
            if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(op)) {
                return false;
            }
            return fits_u32(x->ne[0]) && fits_g12_yz(x->ne[1], is_gfx12) && fits_g12_yz(x->ne[2], is_gfx12) &&
                   fits_u32_size(x->nb[1]) && fits_u32_size(x->nb[2]) &&
                   fits_u32_size(w->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_FILL: {
            if (!ggml_is_contiguous(op)) return false;
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_BF16) {
                return false;
            }
            return fits_u32(ggml_nelements(op));
        }

        case GGML_OP_ARANGE: {
            if (!ggml_is_contiguous(op)) return false;
            if (op->type != GGML_TYPE_F32) return false;
            return fits_u32(ggml_nelements(op));
        }

        case GGML_OP_GATED_DELTA_NET: {
            for (int i = 0; i < 6; ++i) {
                if (!op->src[i] || op->src[i]->type != GGML_TYPE_F32) return false;
            }
            if (op->type != GGML_TYPE_F32) return false;
            const int32_t K = ggml_get_op_params_i32(op, 0);
            if (K < 1) return false;
            if (op->src[6] != nullptr) {
                if (K != 1) return false;
                const struct ggml_tensor * pk    = op->src[6];
                const struct ggml_tensor * pv    = op->src[7];
                const struct ggml_tensor * pgb   = op->src[8];
                const struct ggml_tensor * n_rep = op->src[9];
                if (!pk || !pv || !pgb || !n_rep) return false;
                if (pk->type != GGML_TYPE_F32 || pv->type != GGML_TYPE_F32 ||
                    pgb->type != GGML_TYPE_F32 || n_rep->type != GGML_TYPE_I32) return false;
                if (pk->nb[0] != sizeof(float) || pv->nb[0] != sizeof(float) ||
                    pgb->nb[0] != sizeof(float) || n_rep->nb[0] != sizeof(int32_t)) return false;
                if (!fits_u32_size(pk->nb[1]) || !fits_u32_size(pk->nb[2]) || !fits_u32_size(pk->nb[3]) ||
                    !fits_u32_size(pv->nb[1]) || !fits_u32_size(pv->nb[2]) || !fits_u32_size(pv->nb[3]) ||
                    !fits_u32_size(pgb->nb[1]) || !fits_u32_size(pgb->nb[2]) || !fits_u32_size(pgb->nb[3])) {
                    return false;
                }
            }
            const struct ggml_tensor * q    = op->src[0];
            const struct ggml_tensor * k    = op->src[1];
            const struct ggml_tensor * v    = op->src[2];
            const struct ggml_tensor * g    = op->src[3];
            const struct ggml_tensor * beta = op->src[4];
            const struct ggml_tensor * st   = op->src[5];
            const int64_t S_v = v->ne[0];
            if (S_v != 16 && S_v != 32 && S_v != 64 && S_v != 128) return false;
            if (q->ne[0] != S_v || k->ne[0] != S_v) return false;
            if (q->ne[1] <= 0 || q->ne[1] != k->ne[1] || (v->ne[1] % q->ne[1]) != 0) return false;
            if (q->ne[3] <= 0 || k->ne[3] <= 0 || (v->ne[3] % q->ne[3]) != 0 || (v->ne[3] % k->ne[3]) != 0) return false;
            if (g->ne[0] != 1 && g->ne[0] != S_v) return false;
            if (beta->ne[0] != 1) return false;
            if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(float) || v->nb[0] != sizeof(float)) return false;
            if (!ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(st)) return false;
            return fits_u32(v->ne[1]) && fits_u32(v->ne[2]) && fits_g12_yz(v->ne[3], is_gfx12) &&
                   fits_u32_size(q->nb[1]) && fits_u32_size(q->nb[2]) && fits_u32_size(q->nb[3]) &&
                   fits_u32_size(k->nb[1]) && fits_u32_size(k->nb[2]) && fits_u32_size(k->nb[3]) &&
                   fits_u32_size(v->nb[1]) && fits_u32_size(v->nb[2]) && fits_u32_size(v->nb[3]) &&
                   fits_u32_size(g->nb[1]) && fits_u32_size(g->nb[2]) && fits_u32_size(g->nb[3]) &&
                   fits_u32_size(beta->nb[1]) && fits_u32_size(beta->nb[2]) && fits_u32_size(beta->nb[3]) &&
                   fits_u32_size(st->nb[3]);
        }

        case GGML_OP_DSV4_HC_PRE: {
            const struct ggml_tensor * x = op->src[0];
            const struct ggml_tensor * w = op->src[1];
            if (!x || !w) return false;
            if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (x->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            const bool gated = ggml_get_op_params_i32(op, 1) != 0;
            if (gated && w->nb[0] != sizeof(float)) return false;
            return fits_u32(x->ne[0]) && fits_u32(x->ne[1]) && fits_u32(x->ne[2]) &&
                   fits_u32_size(x->nb[1]) && fits_u32_size(x->nb[2]) &&
                   fits_u32_size(w->nb[0]) && fits_u32_size(w->nb[1]) && fits_u32_size(w->nb[2]) &&
                   fits_u32_size(op->nb[1]);
        }

        case GGML_OP_DSV4_HC_POST: {
            const struct ggml_tensor * x = op->src[0];
            const struct ggml_tensor * r = op->src[1];
            const struct ggml_tensor * p = op->src[2];
            const struct ggml_tensor * c = op->src[3];
            if (!x || !r || !p) return false;
            if (x->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 ||
                p->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (c && c->type != GGML_TYPE_F32) return false;
            if (x->nb[0] != sizeof(float) || r->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            return fits_u32(x->ne[0]) && fits_u32(r->ne[1]) && fits_u32(x->ne[1]) &&
                   fits_u32_size(x->nb[1]) && fits_u32_size(r->nb[1]) && fits_u32_size(r->nb[2]) &&
                   fits_u32_size(p->nb[0]) && fits_u32_size(p->nb[1]) &&
                   (!c || (fits_u32_size(c->nb[0]) && fits_u32_size(c->nb[1]) && fits_u32_size(c->nb[2]))) &&
                   fits_u32_size(op->nb[1]) && fits_u32_size(op->nb[2]);
        }

        case GGML_OP_LIGHTNING_INDEXER: {
            const struct ggml_tensor * q = op->src[0];
            const struct ggml_tensor * k = op->src[1];
            const struct ggml_tensor * w = op->src[2];
            const struct ggml_tensor * m = op->src[3];
            if (!q || !k || !w || !m) return false;
            if (q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
                m->type != GGML_TYPE_F16 || op->type != GGML_TYPE_F32) return false;
            if (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) return false;
            if (q->nb[0] != sizeof(float) || k->nb[0] != ggml_type_size(k->type) ||
                w->nb[0] != sizeof(float) || m->nb[0] != sizeof(uint16_t) ||
                op->nb[0] != sizeof(float)) return false;
            if (m->ne[3] <= 0) return false;
            return fits_u32(q->ne[0]) && fits_u32(q->ne[1]) && fits_u32(q->ne[2]) &&
                   fits_u32(q->ne[3]) && fits_u32(k->ne[2]) && fits_u32(m->ne[3]) &&
                   fits_u32_size(q->nb[1]) && fits_u32_size(q->nb[2]) && fits_u32_size(q->nb[3]) &&
                   fits_u32_size(k->nb[2]) && fits_u32_size(k->nb[3]) &&
                   fits_u32_size(w->nb[1]) && fits_u32_size(w->nb[3]) &&
                   fits_u32_size(m->nb[1]) && fits_u32_size(m->nb[3]) &&
                   fits_u32_size(op->nb[1]) && fits_u32_size(op->nb[3]);
        }

        case GGML_OP_TOP_K_MASK: {
            const struct ggml_tensor * mask   = op->src[0];
            const struct ggml_tensor * top_k  = op->src[1];
            const struct ggml_tensor * score  = op->src[2];
            const struct ggml_tensor * blocks = op->src[3];
            const struct ggml_tensor * extra  = op->src[4];
            if (!mask || !top_k) return false;
            if (mask->type != op->type || (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16)) {
                return false;
            }
            if (!ggml_is_contiguous(op) || mask->nb[0] != ggml_type_size(mask->type)) return false;
            if (top_k->type != GGML_TYPE_I32) return false;
            if (score && score->type != GGML_TYPE_F32) return false;
            if (blocks && blocks->type != GGML_TYPE_I32) return false;
            if (extra && extra->type != GGML_TYPE_I32) return false;
            if ((mask->ne[1] != 1 && mask->ne[1] != op->ne[1]) ||
                (mask->ne[2] != 1 && mask->ne[2] != op->ne[2]) ||
                (mask->ne[3] != 1 && mask->ne[3] != op->ne[3])) {
                return false;
            }
            if (op->ne[2] > 65535 || op->ne[3] > 65535) return false;
            return fits_u32(ggml_nelements(op)) &&
                   fits_u32(mask->ne[0]) && fits_u32(top_k->ne[0]) &&
                   fits_u32(op->ne[1]) && fits_u32(op->ne[2]) && fits_u32(op->ne[3]) &&
                   fits_u32_size(mask->nb[1]) && fits_u32_size(mask->nb[2]) && fits_u32_size(mask->nb[3]) &&
                   fits_u32_size(top_k->nb[0]) && fits_u32_size(top_k->nb[1]) &&
                   fits_u32_size(top_k->nb[2]) && fits_u32_size(top_k->nb[3]) &&
                   (!score || (fits_u32_size(score->nb[0]) && fits_u32_size(score->nb[1]) &&
                               fits_u32_size(score->nb[2]) && fits_u32_size(score->nb[3]))) &&
                   (!blocks || (fits_u32(blocks->ne[0]) && fits_u32(blocks->ne[1]) &&
                                fits_u32_size(blocks->nb[0]) && fits_u32_size(blocks->nb[1]))) &&
                   (!extra || (fits_u32(extra->ne[0]) && fits_u32_size(extra->nb[0]) &&
                               fits_u32_size(extra->nb[1]) && fits_u32_size(extra->nb[2]) &&
                               fits_u32_size(extra->nb[3]))) &&
                   fits_u32_size(op->nb[1]) && fits_u32_size(op->nb[2]) && fits_u32_size(op->nb[3]);
        }

        case GGML_OP_CUMSUM: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            return fits_u32(op->ne[0]) && fits_u32(op->ne[1]) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_TRI: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            const int32_t ttype = ggml_get_op_params_i32(op, 0);
            if (ttype < 0 || ttype > 3) return false;
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) &&
                   fits_u32_size(src0->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_DIAG: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (src0->ne[1] != 1 || op->ne[0] != src0->ne[0] || op->ne[1] != src0->ne[0]) return false;
            if (src0->ne[2] != op->ne[2] || src0->ne[3] != op->ne[3]) return false;
            return fits_g12_yz(op->ne[0], is_gfx12) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_SOLVE_TRI: {
            const struct ggml_tensor * a = op->src[0];
            const struct ggml_tensor * b = op->src[1];
            if (!a || !b || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
                return false;
            }
            if (a->ne[0] != a->ne[1] || op->ne[0] != b->ne[0] || op->ne[1] != b->ne[1] || op->ne[1] != a->ne[0]) {
                return false;
            }
            if (a->ne[2] != b->ne[2] || b->ne[2] != op->ne[2] || a->ne[3] != b->ne[3] || b->ne[3] != op->ne[3]) {
                return false;
            }
            return fits_u32(a->ne[0]) && fits_u32(b->ne[0]) &&
                   fits_u32_size(a->nb[1]) && fits_u32_size(a->nb[2]) &&
                   fits_u32_size(b->nb[1]) && fits_u32_size(b->nb[2]) &&
                   fits_u32_size(op->nb[1]) && fits_u32_size(op->nb[2]);
        }

        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K: {
            const struct ggml_tensor * src0 = op->src[0];
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(int32_t)) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) return false;
            if (src0->ne[0] <= 0 || src0->ne[0] > 1024 || op->ne[0] <= 0 || op->ne[0] > 1024) {
                return false;
            }
            if (op->op == GGML_OP_ARGSORT) {
                const int32_t order = ggml_get_op_params_i32(op, 0);
                if (order != GGML_SORT_ORDER_ASC && order != GGML_SORT_ORDER_DESC) return false;
            }
            return fits_u32(ggml_nrows(src0)) && fits_u32_size(src0->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_KDA_CONV: {
            const struct ggml_tensor * st = op->src[0];
            const int32_t n_streams = (ggml_get_op_params_i32(op, 1) == 1) ? 1 : 3;
            if (!st || st->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            for (int qkv = 0; qkv < n_streams; ++qkv) {
                const struct ggml_tensor * x = op->src[1 + qkv];
                const struct ggml_tensor * w = op->src[4 + qkv];
                if (!x || !w || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) return false;
                if (!ggml_is_contiguous(x) || !ggml_is_contiguous(w)) return false;
            }
            if (st->nb[0] != sizeof(float) || !ggml_is_contiguous(op)) return false;
            const int64_t d_conv  = op->src[4]->ne[0];
            const int64_t d_inner = op->src[4]->ne[1];
            const int64_t n_seqs  = st->ne[1];
            const int64_t n_tok   = op->src[1]->ne[1];
            if (d_conv <= 0 || d_inner <= 0 || n_seqs <= 0 || n_tok <= 0 || (n_tok % n_seqs) != 0) {
                return false;
            }
            return fits_u32(d_conv) && fits_u32(d_inner) && fits_u32(n_seqs) &&
                   fits_u32(n_tok / n_seqs) && fits_u32(st->ne[0]) &&
                   fits_u32(st->nb[1] / sizeof(float));
        }

        case GGML_OP_KDA_STEP: {
            const struct ggml_tensor * s    = op->src[0];
            const struct ggml_tensor * q    = op->src[1];
            const struct ggml_tensor * k    = op->src[2];
            const struct ggml_tensor * v    = op->src[3];
            const struct ggml_tensor * gk   = op->src[4];
            const struct ggml_tensor * beta = op->src[5];
            if (!s || !q || !k || !v || !gk || !beta || op->type != GGML_TYPE_F32) return false;
            if (s->type != GGML_TYPE_F32 && s->type != GGML_TYPE_F16 && s->type != GGML_TYPE_BF16) {
                return false;
            }
            if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
                gk->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_is_contiguous(s) || !ggml_is_contiguous(op)) return false;
            if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(float) || v->nb[0] != sizeof(float) ||
                gk->nb[0] != sizeof(float)) {
                return false;
            }
            const float gated = ggml_get_op_params_f32(op, 3);
            if (gated != 0.0f) {
                const struct ggml_tensor * dtp = op->src[6];
                const struct ggml_tensor * ap  = op->src[7];
                if (!dtp || !ap || dtp->type != GGML_TYPE_F32 || ap->type != GGML_TYPE_F32) return false;
                if (!ggml_is_contiguous(dtp) || !ggml_is_contiguous(ap)) return false;
            }
            if (s->ne[1] <= 0 || s->ne[1] > 128 || s->ne[0] <= 0 || s->ne[2] <= 0 || s->ne[3] <= 0) {
                return false;
            }
            const int64_t o_elems = s->ne[0] * s->ne[2] * q->ne[2] * s->ne[3];
            return fits_u32(s->ne[0]) && fits_u32(s->ne[1]) && fits_u32(s->ne[2]) &&
                   fits_u32(s->ne[3]) && fits_u32(q->ne[1]) && fits_u32(q->ne[2]) &&
                   fits_u32(o_elems)  && fits_u32_size(q->nb[1]) && fits_u32_size(q->nb[2]) &&
                   fits_u32_size(q->nb[3]) && fits_u32_size(k->nb[1]) && fits_u32_size(k->nb[2]) &&
                   fits_u32_size(k->nb[3]) && fits_u32_size(v->nb[1]) && fits_u32_size(v->nb[2]) &&
                   fits_u32_size(v->nb[3]) && fits_u32_size(gk->nb[1]) && fits_u32_size(gk->nb[2]) &&
                   fits_u32_size(gk->nb[3]) && fits_u32_size(beta->nb[0]) &&
                   fits_u32_size(beta->nb[2]) && fits_u32_size(beta->nb[3]);
        }

        case GGML_OP_FLASH_ATTN_EXT: {
            const struct ggml_tensor * q     = op->src[0];
            const struct ggml_tensor * k     = op->src[1];
            const struct ggml_tensor * v     = op->src[2];
            const struct ggml_tensor * mask  = op->src[3];
            const struct ggml_tensor * sinks = op->src[4];
            const struct ggml_tensor * rows  = op->src[5];
            const struct ggml_tensor * bias  = op->src[6];
            const struct ggml_tensor * bidxs = op->src[7];
            if (!q || !k || !v) return false;
            if (rows) return false; // sparse kv_rows not yet supported
            if (q->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if ((k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) ||
                (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_F32)) {
                return false;
            }
            if (mask && (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(uint16_t))) return false;
            if (sinks && (sinks->type != GGML_TYPE_F32 || sinks->ne[2] > 1)) return false;
            if (q->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) return false;
            const int64_t DK = k->ne[0];
            const int64_t DV = v->ne[0];
            if (DK <= 0 || DK > 576 || DV <= 0 || DV > 512) return false;
            if (bias || bidxs) {
                if (!bias || !bidxs || !mask || !ggml_flash_attn_ext_bias_is_indexed(op)) return false;
                if (bias->type != GGML_TYPE_F32 || bias->nb[0] != sizeof(float)) return false;
                if (bidxs->type != GGML_TYPE_I32 || bidxs->nb[0] != sizeof(int32_t)) return false;
                if ((DK & 3) != 0 || (DV & 3) != 0 || DK > 128 || DV > 128) return false;
                if (!fits_u32(bias->ne[0]) || !fits_u32_size(bias->nb[1]) ||
                    !fits_u32_size(bias->nb[2]) || !fits_u32_size(bidxs->nb[1])) {
                    return false;
                }
            }
            if (q->ne[2] <= 0 || k->ne[2] <= 0 || (q->ne[2] % k->ne[2]) != 0) return false;
            return fits_u32(DK) && fits_u32(DV) && fits_u32(q->ne[1]) && fits_u32(k->ne[1]) &&
                   fits_u32(q->ne[2]) && fits_u32(q->ne[3]) &&
                   fits_u32_size(q->nb[1]) && fits_u32_size(q->nb[2]) && fits_u32_size(q->nb[3]) &&
                   fits_u32_size(k->nb[1]) && fits_u32_size(k->nb[2]) && fits_u32_size(k->nb[3]) &&
                   fits_u32_size(v->nb[1]) && fits_u32_size(v->nb[2]) && fits_u32_size(v->nb[3]) &&
                   fits_u32_size(op->nb[1]) && fits_u32_size(op->nb[2]) && fits_u32_size(op->nb[3]);
        }

        case GGML_OP_QTIP_MUL_MAT:
        case GGML_OP_QTIP_MUL_MAT_ID: {
            const bool is_id = (op->op == GGML_OP_QTIP_MUL_MAT_ID);
            const struct ggml_tensor * packed = op->src[0];
            const struct ggml_tensor * scales = op->src[1];
            const struct ggml_tensor * inits  = op->src[2];
            const struct ggml_tensor * cb     = op->src[3];
            const struct ggml_tensor * x      = op->src[4];
            const struct ggml_tensor * ids    = is_id ? op->src[5] : nullptr;
            if (!packed || !scales || !inits || !cb || !x || (is_id && !ids)) return false;
            if (op->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || cb->type != GGML_TYPE_F32) return false;
            if (is_id && ids->type != GGML_TYPE_I32) return false;
            if (x->nb[0] != sizeof(float) || op->nb[0] != sizeof(float) || cb->nb[0] != sizeof(float)) return false;
            int32_t op_p[4] = { 0, 0, 0, 0 };
            std::memcpy(op_p, op->op_params, sizeof(op_p));
            const uint32_t d_in       = static_cast<uint32_t>(op_p[0]);
            const uint32_t L          = static_cast<uint32_t>(op_p[1]);
            const uint32_t R          = static_cast<uint32_t>(op_p[2]);
            const uint32_t group_size = static_cast<uint32_t>(op_p[3]);
            if (L < 1u || L > 12u || (R != 2u && R != 4u) || group_size == 0u) return false;
            const uint32_t vpw = (R == 4u) ? 8u : 16u;
            if ((d_in % vpw) != 0u || (group_size % vpw) != 0u) return false;
            const uint32_t wpg = group_size / vpw;
            if (wpg == 0u || (wpg & (wpg - 1u)) != 0u) return false;
            if ((packed->nb[1] & 3u) != 0u || (is_id && (packed->nb[2] & 3u) != 0u)) return false;
            if (is_id && x->ne[1] != 1 && x->ne[1] != op->ne[1]) return false;
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) && fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(packed->nb[1]) && fits_u32_size(scales->nb[1]) && fits_u32_size(inits->nb[1]) &&
                   fits_u32_size(x->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_FLUTE_LUT_MUL_MAT:
        case GGML_OP_FLUTE_LUT_MUL_MAT_ID: {
            const bool is_id = (op->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID);
            const struct ggml_tensor * packed = op->src[0];
            const struct ggml_tensor * scales = op->src[1];
            const struct ggml_tensor * lut    = op->src[2];
            const struct ggml_tensor * x      = op->src[3];
            const struct ggml_tensor * ids    = is_id ? op->src[4] : nullptr;
            const struct ggml_tensor * l1     = is_id ? op->src[5] : op->src[4];
            const struct ggml_tensor * l2     = is_id ? op->src[6] : op->src[5];
            if (!packed || !scales || !lut || !x || (is_id && !ids)) return false;
            if (op->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || lut->type != GGML_TYPE_F32) return false;
            if (is_id && ids->type != GGML_TYPE_I32) return false;
            if (x->nb[0] != sizeof(float) || op->nb[0] != sizeof(float) || lut->nb[0] != sizeof(float)) return false;
            int32_t op_p[3] = { 0, 0, 0 };
            std::memcpy(op_p, op->op_params, sizeof(op_p));
            const uint32_t bits       = static_cast<uint32_t>(op_p[0]);
            const uint32_t group_size = static_cast<uint32_t>(op_p[1]);
            const uint32_t rank       = static_cast<uint32_t>(op_p[2]);
            if ((bits != 4u && bits != 2u) || group_size == 0u) return false;
            const uint32_t vpw = (bits == 4u) ? 8u : 16u;
            const uint32_t d_in = static_cast<uint32_t>(x->ne[0]);
            if ((d_in % vpw) != 0u || (group_size % vpw) != 0u) return false;
            const uint32_t wpg = group_size / vpw;
            if (wpg == 0u || (wpg & (wpg - 1u)) != 0u) return false;
            if ((packed->nb[1] & 3u) != 0u || (is_id && (packed->nb[2] & 3u) != 0u)) return false;
            if (rank > 0u && (!l1 || !l2 || l1->type != GGML_TYPE_F16 || l2->type != GGML_TYPE_F16)) return false;
            if (is_id && x->ne[1] != 1 && x->ne[1] != op->ne[1]) return false;
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) && fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(packed->nb[1]) && fits_u32_size(scales->nb[1]) &&
                   fits_u32_size(x->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_BITCOS_MUL_MAT:
        case GGML_OP_BITCOS_MUL_MAT_ID: {
            const bool is_id = (op->op == GGML_OP_BITCOS_MUL_MAT_ID);
            const struct ggml_tensor * bitmap     = op->src[0];
            const struct ggml_tensor * signs      = op->src[1];
            const struct ggml_tensor * row_nz_off = op->src[2];
            const struct ggml_tensor * scales     = op->src[3];
            const struct ggml_tensor * x          = op->src[4];
            const struct ggml_tensor * ids        = is_id ? op->src[5] : nullptr;
            const struct ggml_tensor * bias       = is_id ? op->src[6] : op->src[5];
            if (!bitmap || !signs || !row_nz_off || !scales || !x || (is_id && !ids)) return false;
            if (op->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) return false;
            if (bitmap->type != GGML_TYPE_I8 || signs->type != GGML_TYPE_I8 || row_nz_off->type != GGML_TYPE_I32) return false;
            if (scales->type != GGML_TYPE_F16 && scales->type != GGML_TYPE_F32) return false;
            if (bias && bias->type != GGML_TYPE_F16 && bias->type != GGML_TYPE_F32) return false;
            if (is_id && ids->type != GGML_TYPE_I32) return false;
            if (x->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            int32_t op_p[2] = { 0, 0 };
            std::memcpy(op_p, op->op_params, sizeof(op_p));
            const uint32_t d_in = static_cast<uint32_t>(op_p[0]);
            if (d_in == 0u || (d_in & 31u) != 0u) return false;
            if ((bitmap->nb[1] & 3u) != 0u || (is_id && (bitmap->nb[2] & 3u) != 0u)) return false;
            if (is_id && x->ne[1] != 1 && x->ne[1] != op->ne[1]) return false;
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) && fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(bitmap->nb[1]) && fits_u32_size(ggml_nbytes(signs)) &&
                   fits_u32_size(x->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_SPARSE_CSR_MUL_MAT:
        case GGML_OP_SPARSE_CSR_MUL_MAT_ID: {
            const bool is_id = (op->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID);
            const struct ggml_tensor * rp  = op->src[0];
            const struct ggml_tensor * ci  = op->src[1];
            const struct ggml_tensor * val = op->src[2];
            const struct ggml_tensor * x   = op->src[3];
            const struct ggml_tensor * ids = is_id ? op->src[4] : nullptr;
            if (!rp || !ci || !val || !x || (is_id && !ids)) return false;
            if (op->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) return false;
            if (rp->type != GGML_TYPE_I32 || ci->type != GGML_TYPE_I32) return false;
            if (val->type != GGML_TYPE_F16 && val->type != GGML_TYPE_F32) return false;
            if (is_id && ids->type != GGML_TYPE_I32) return false;
            if (!ggml_is_contiguous(rp) || !ggml_is_contiguous(ci) || !ggml_is_contiguous(val)) return false;
            if (x->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (is_id && x->ne[1] != 1 && x->ne[1] != op->ne[1]) return false;
            return fits_u32(op->ne[0]) && fits_g12_yz(op->ne[1], is_gfx12) && fits_g12_yz(op->ne[2], is_gfx12) &&
                   fits_u32_size(x->nb[1]) && fits_u32_size(op->nb[1]);
        }

        case GGML_OP_SUPER_EXPERT_ROUTE: {
            const struct ggml_tensor * ids    = op->src[0];
            const struct ggml_tensor * se_ids = op->src[1];
            if (!ids || !se_ids) return false;
            if (ids->type != GGML_TYPE_I32 || se_ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(se_ids)) {
                return false;
            }
            const int32_t mode = ggml_get_op_params_i32(op, 0);
            if (mode == 0 && op->type != GGML_TYPE_I32) return false;
            if (mode == 1 && op->type != GGML_TYPE_F32) return false;
            if (mode != 0 && mode != 1) return false;
            return fits_u32(ids->ne[0]) && fits_g12_yz(ids->ne[1], is_gfx12) && fits_u32(se_ids->ne[0]) &&
                   fits_u32_size(ids->nb[0]) && fits_u32_size(ids->nb[1]);
        }

        default:
            return false;
    }
}

static int launch_async_locked(kiln_device_state * state,
                               int kernel_index,
                               uint32_t wg_x,
                               uint32_t grid_x,
                               uint32_t grid_y,
                               const void * kernarg,
                               kiln_gpu_buffer * const * bufs,
                               uint32_t buf_count,
                               int barrier,
                               uint32_t grid_z = 1u) {
    if (grid_x == 0 || grid_y == 0 || grid_z == 0) {
        return 0;
    }
    if (state->is_gfx12 && (grid_y > 65535u || grid_z > 65535u)) {
        GGML_LOG_ERROR("KILN: GFX12 grid_y=%u / grid_z=%u exceeds 16-bit ttmp7 limit (kernel=%d)\n",
                       grid_y, grid_z, kernel_index);
        return -EINVAL;
    }
    // Deduplicate buffer list for PM4 fallback safety.
    kiln_gpu_buffer * unique_bufs[16];
    uint32_t nunique = 0;
    for (uint32_t i = 0; i < buf_count && nunique < 16; ++i) {
        if (!bufs[i]) continue;
        bool seen = false;
        for (uint32_t j = 0; j < nunique; ++j) {
            if (unique_bufs[j] == bufs[i]) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            unique_bufs[nunique++] = bufs[i];
        }
    }

    struct kiln_gpu_kernel k = {};
    k.kernel_index       = kernel_index;
    k.workgroup_size[0]  = wg_x;
    k.workgroup_size[1]  = 1u;
    k.workgroup_size[2]  = 1u;
    k.grid_workgroups[0] = grid_x;
    k.grid_workgroups[1] = grid_y;
    k.grid_workgroups[2] = grid_z;
    k.kernarg            = kernarg;
    k.buffers            = unique_bufs;
    k.buffer_count       = nunique;

    int eff_barrier = 0;
    if (barrier == 4) {
        if (state->cur_barrier || state->gl1_dirty) {
            eff_barrier = 2; // Hardware acquire_scope=1 once before cached matmul/attention reads
        }
    } else if (barrier >= 2) {
        eff_barrier = barrier;
    } else if (barrier == 1 && state->cur_barrier) {
        eff_barrier = state->shader_glc_coherent ? 3 : 1;
    }
    if (state->graph_first_dispatch) {
        if (state->shader_glc_coherent) {
            eff_barrier = 2; // Invalidate GL0/GL1 once per graph to observe any host tensor_set writes
        }
        state->graph_first_dispatch = false;
    }
    if (eff_barrier) {
        state->cur_issued_barrier = true;
        state->cur_barrier = 0;
        if (eff_barrier == 1 || eff_barrier == 2) {
            state->gl1_dirty = false;
        } else if (eff_barrier == 3) {
            state->gl1_dirty = true;
        }
    }

    static const bool kprofile = (std::getenv("GGML_KILN_KPROFILE") != nullptr);
    std::chrono::steady_clock::time_point kt0;
    if (kprofile) {
        if (state->pending_async) {
            (void) kiln_gpu_flush(state->gpu);
            (void) kiln_gpu_wait_idle(state->gpu, KILN_WAIT_TIMEOUT_MS);
            state->pending_async = false;
        }
        kt0 = std::chrono::steady_clock::now();
    }
    int rc = kiln_gpu_launch_kernel_async(state->gpu, state->code_obj, &k, eff_barrier);
    if (rc == 0) {
        state->pending_async = true;
        state->prof_launches++;
        if (eff_barrier) state->prof_barriers++;
        if (kprofile) {
            (void) kiln_gpu_flush(state->gpu);
            (void) kiln_gpu_wait_idle(state->gpu, KILN_WAIT_TIMEOUT_MS);
            state->pending_async = false;
            const uint64_t dt = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - kt0).count());
            const size_t ui = static_cast<size_t>(kernel_index);
            if (ui < state->prof_k_calls.size()) {
                state->prof_k_calls[ui]++;
                if (eff_barrier) state->prof_k_barriers[ui]++;
                state->prof_k_ns[ui] += dt;
            }
        }
    }
    return rc;
}

static uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

static bool ranges_overlap(const kiln_va_range & a, const kiln_va_range & b);


struct ka_quantize_q8_1_fast_t {
    uint64_t x_va;
    uint64_t y_va;
    uint32_t n_blocks;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t n_rows;
};

static bool use_q4_dot4_enabled() {
    static const int en = []() {
        const char * e = std::getenv("GGML_KILN_Q4_DOT4");
        return (!e || std::strcmp(e, "0") != 0) ? 1 : 0;
    }();
    return en != 0;
}

static bool ensure_q8_1_locked(kiln_device_state * state,
                               uint64_t x_va, kiln_gpu_buffer * x_bo,
                               uint32_t K, uint32_t n_rows, uint32_t x_stride,
                               uint64_t & out_q8_va, kiln_gpu_buffer *& out_q8_bo,
                               uint32_t & out_q8_stride) {
    if ((K & 31u) != 0u || K == 0u || n_rows == 0u) return false;
    const uint32_t n_blocks  = K / 32u;
    const uint32_t q8_stride = n_blocks * 48u;
    const size_t   req_bytes = std::max<size_t>(65536u, static_cast<size_t>(n_rows) * q8_stride);
    const uint64_t x_bytes   = static_cast<uint64_t>(n_rows - 1u) * x_stride + static_cast<uint64_t>(K) * 4u;

    for (int s = 0; s < 16; ++s) {
        auto & sl = state->q8_1_cache[s];
        if (sl.bo && sl.x_va == x_va && sl.K == K && sl.n_rows == n_rows && (n_rows == 1u || sl.x_stride == x_stride)) {
            out_q8_va     = kiln_gpu_buffer_address(sl.bo);
            out_q8_bo     = sl.bo;
            out_q8_stride = sl.q8_stride;
            return true;
        }
    }

    int slot_idx = state->q8_1_lru;
    state->q8_1_lru = (slot_idx + 1) & 15;
    auto & sl = state->q8_1_cache[slot_idx];

    if (!sl.bo || sl.sz < req_bytes) {
        ensure_idle_locked(state);
        clear_captured_graphs_locked(state);
        if (sl.bo) {
            kiln_gpu_buffer_free(sl.bo);
            sl.bo = nullptr;
            sl.sz = 0;
        }
        if (kiln_gpu_buffer_alloc(state->gpu, req_bytes, KILN_GPU_HEAP_GTT, &sl.bo) != 0) {
            return false;
        }
        sl.sz   = req_bytes;
        sl.x_va = 0;
    }

    const uint64_t q8_va = kiln_gpu_buffer_address(sl.bo);
    ka_quantize_q8_1_fast_t qka = {};
    qka.x_va     = x_va;
    qka.y_va     = q8_va;
    qka.n_blocks = n_blocks;
    qka.x_stride = x_stride;
    qka.y_stride = q8_stride;
    qka.n_rows   = n_rows;
    kiln_gpu_buffer * qbufs[2] = { x_bo, sl.bo };
    int qrc = launch_async_locked(state, state->kernels.quantize_f32_to_q8_1_fast,
                                  128u, div_ceil_u32(n_blocks, 4u), n_rows,
                                  &qka, qbufs, 2u, 4);
    if (qrc != 0) return false;
    // Consumer must wait for quantize_f32_to_q8_1_fast + invalidate GL0/GL1.
    state->cur_barrier = 1;

    sl.x_va      = x_va;
    sl.x_bytes   = x_bytes;
    sl.K         = K;
    sl.n_rows    = n_rows;
    sl.x_stride  = x_stride;
    sl.q8_stride = q8_stride;
    out_q8_va     = q8_va;
    out_q8_bo     = sl.bo;
    out_q8_stride = q8_stride;
    return true;
}

// Reserve a q8_1_cache slot for a producer kernel that writes q8_1_fast directly alongside f32!
static bool alloc_q8_1_slot_locked(kiln_device_state * state,
                                   uint64_t /*dst_f32_va*/, uint32_t K, uint32_t n_rows, uint32_t dst_stride,
                                   uint64_t & out_q8_va, kiln_gpu_buffer *& out_q8_bo,
                                   uint32_t & out_q8_stride, int & out_slot_idx) {
    if ((K & 31u) != 0u || K == 0u || n_rows == 0u) return false;
    const uint32_t n_blocks  = K / 32u;
    const uint32_t q8_stride = n_blocks * 48u;
    const size_t   req_bytes = std::max<size_t>(65536u, static_cast<size_t>(n_rows) * q8_stride);
    int slot_idx = state->q8_1_lru;
    state->q8_1_lru = (slot_idx + 1) & 15;
    auto & sl = state->q8_1_cache[slot_idx];
    if (!sl.bo || sl.sz < req_bytes) {
        ensure_idle_locked(state);
        clear_captured_graphs_locked(state);
        if (sl.bo) { kiln_gpu_buffer_free(sl.bo); sl.bo = nullptr; sl.sz = 0; }
        if (kiln_gpu_buffer_alloc(state->gpu, req_bytes, KILN_GPU_HEAP_GTT, &sl.bo) != 0) return false;
        sl.sz   = req_bytes;
        sl.x_va = 0;
    }
    sl.x_va      = 0; // populated after record_dirty_range_locked(dst_f32_va) so it doesn't self-invalidate!
    sl.x_bytes   = static_cast<uint64_t>(n_rows - 1u) * dst_stride + static_cast<uint64_t>(K) * 4u;
    sl.K         = K;
    sl.n_rows    = n_rows;
    sl.x_stride  = dst_stride;
    sl.q8_stride = q8_stride;
    out_q8_va     = kiln_gpu_buffer_address(sl.bo);
    out_q8_bo     = sl.bo;
    out_q8_stride = q8_stride;
    out_slot_idx  = slot_idx;
    return true;
}

static bool has_q8_1_cached_locked(kiln_device_state * state, uint64_t x_va, uint32_t K, uint32_t n_rows) {
    for (int s = 0; s < 16; ++s) {
        const auto & sl = state->q8_1_cache[s];
        if (sl.bo && sl.x_va == x_va && sl.K == K && sl.n_rows == n_rows) return true;
    }
    return false;
}

static bool alloc_q8_pq_slot_locked(kiln_device_state * state,
                                    uint64_t /*dst_f32_va*/, uint32_t K, uint32_t n_rows, uint32_t dst_stride,
                                    uint64_t & out_q8_va, kiln_gpu_buffer *& out_q8_bo,
                                    uint32_t & out_q8_stride, int & out_slot_idx) {
    if ((K & 127u) != 0u || K == 0u || n_rows == 0u) return false;
    const uint32_t n_blocks  = K / 128u;
    const uint32_t q8_stride = n_blocks * 144u;
    const size_t   req_bytes = std::max<size_t>(65536u, static_cast<size_t>(n_rows) * q8_stride);
    int slot_idx = state->q8_pq_lru;
    state->q8_pq_lru = (slot_idx + 1) & 15;
    auto & sl = state->q8_pq_cache[slot_idx];
    if (!sl.bo || sl.sz < req_bytes) {
        ensure_idle_locked(state);
        clear_captured_graphs_locked(state);
        if (sl.bo) { kiln_gpu_buffer_free(sl.bo); sl.bo = nullptr; sl.sz = 0; }
        if (kiln_gpu_buffer_alloc(state->gpu, req_bytes, KILN_GPU_HEAP_GTT, &sl.bo) != 0) return false;
        sl.sz   = req_bytes;
        sl.x_va = 0;
    }
    sl.x_va      = 0;
    sl.x_bytes   = static_cast<uint64_t>(n_rows - 1u) * dst_stride + static_cast<uint64_t>(K) * 4u;
    sl.K         = K;
    sl.n_rows    = n_rows;
    sl.x_stride  = dst_stride;
    sl.q8_stride = q8_stride;
    out_q8_va     = kiln_gpu_buffer_address(sl.bo);
    out_q8_bo     = sl.bo;
    out_q8_stride = q8_stride;
    out_slot_idx  = slot_idx;
    return true;
}

// Cached FWHT-128 + Q8_PQ128 (144 B / 128 floats) quantizer for PQ4_1 decode kernels.
static bool ensure_q8_pq_locked(kiln_device_state * state,
                                uint64_t x_va, kiln_gpu_buffer * x_bo,
                                uint32_t K, uint32_t n_rows, uint32_t x_stride,
                                uint64_t & out_q8_va, kiln_gpu_buffer *& out_q8_bo,
                                uint32_t & out_q8_stride) {
    if ((K & 127u) != 0u || K == 0u || n_rows == 0u) return false;
    const uint32_t n_blocks  = K / 128u;
    const uint32_t q8_stride = n_blocks * 144u;
    const size_t   req_bytes = std::max<size_t>(65536u, static_cast<size_t>(n_rows) * q8_stride);
    const uint64_t x_bytes   = static_cast<uint64_t>(n_rows - 1u) * x_stride + static_cast<uint64_t>(K) * 4u;

    for (int s = 0; s < 16; ++s) {
        auto & sl = state->q8_pq_cache[s];
        if (sl.bo && sl.x_va == x_va && sl.K == K && sl.n_rows == n_rows && (n_rows == 1u || sl.x_stride == x_stride)) {
            out_q8_va     = kiln_gpu_buffer_address(sl.bo);
            out_q8_bo     = sl.bo;
            out_q8_stride = sl.q8_stride;
            return true;
        }
    }

    int slot_idx = state->q8_pq_lru;
    state->q8_pq_lru = (slot_idx + 1) & 15;
    auto & sl = state->q8_pq_cache[slot_idx];
    if (!sl.bo || sl.sz < req_bytes) {
        ensure_idle_locked(state);
        clear_captured_graphs_locked(state);
        if (sl.bo) { kiln_gpu_buffer_free(sl.bo); sl.bo = nullptr; sl.sz = 0; }
        if (kiln_gpu_buffer_alloc(state->gpu, req_bytes, KILN_GPU_HEAP_GTT, &sl.bo) != 0) return false;
        sl.sz   = req_bytes;
        sl.x_va = 0;
    }

    const uint64_t q8_va = kiln_gpu_buffer_address(sl.bo);
    ka_quantize_q8_1_fast_t qka = {};
    qka.x_va     = x_va;
    qka.y_va     = q8_va;
    qka.n_blocks = n_blocks;
    qka.x_stride = x_stride;
    qka.y_stride = q8_stride;
    qka.n_rows   = n_rows;
    kiln_gpu_buffer * qbufs[2] = { x_bo, sl.bo };
    int qrc = launch_async_locked(state, state->kernels.quantize_f32_to_q8_pq128,
                                  128u, div_ceil_u32(n_blocks, 4u), n_rows,
                                  &qka, qbufs, 2u, 4);
    if (qrc != 0) return false;
    state->cur_barrier = 1;

    sl.x_va      = x_va;
    sl.x_bytes   = x_bytes;
    sl.K         = K;
    sl.n_rows    = n_rows;
    sl.x_stride  = x_stride;
    sl.q8_stride = q8_stride;
    out_q8_va     = q8_va;
    out_q8_bo     = sl.bo;
    out_q8_stride = q8_stride;
    return true;
}

// Cached FWHT-128 -> F32 activation rotation for PQ4_1 WMMA prefill kernels.
static bool ensure_fwht_f32_locked(kiln_device_state * state,
                                   uint64_t x_va, kiln_gpu_buffer * x_bo,
                                   uint32_t K, uint32_t n_rows, uint32_t x_stride,
                                   uint64_t & out_y_va, kiln_gpu_buffer *& out_y_bo,
                                   uint32_t & out_y_stride) {
    if ((K & 127u) != 0u || K == 0u || n_rows == 0u) return false;
    const uint32_t n_blocks = K / 128u;
    const uint32_t y_stride = K * 4u;
    const size_t   req_bytes = std::max<size_t>(65536u, static_cast<size_t>(n_rows) * y_stride);
    const uint64_t x_bytes   = static_cast<uint64_t>(n_rows - 1u) * x_stride + static_cast<uint64_t>(K) * 4u;

    for (int s = 0; s < 4; ++s) {
        auto & sl = state->fwht_f32_cache[s];
        if (sl.bo && sl.x_va == x_va && sl.K == K && sl.n_rows == n_rows && (n_rows == 1u || sl.x_stride == x_stride)) {
            out_y_va     = kiln_gpu_buffer_address(sl.bo);
            out_y_bo     = sl.bo;
            out_y_stride = sl.q8_stride;
            return true;
        }
    }

    int slot_idx = state->fwht_f32_lru;
    state->fwht_f32_lru = (slot_idx + 1) & 3;
    auto & sl = state->fwht_f32_cache[slot_idx];
    if (!sl.bo || sl.sz < req_bytes) {
        ensure_idle_locked(state);
        clear_captured_graphs_locked(state);
        if (sl.bo) { kiln_gpu_buffer_free(sl.bo); sl.bo = nullptr; sl.sz = 0; }
        if (kiln_gpu_buffer_alloc(state->gpu, req_bytes, KILN_GPU_HEAP_GTT, &sl.bo) != 0) return false;
        sl.sz   = req_bytes;
        sl.x_va = 0;
    }

    const uint64_t y_va = kiln_gpu_buffer_address(sl.bo);
    ka_quantize_q8_1_fast_t qka = {};
    qka.x_va     = x_va;
    qka.y_va     = y_va;
    qka.n_blocks = n_blocks;
    qka.x_stride = x_stride;
    qka.y_stride = y_stride;
    qka.n_rows   = n_rows;
    kiln_gpu_buffer * qbufs[2] = { x_bo, sl.bo };
    int qrc = launch_async_locked(state, state->kernels.fwht128_f32_to_f32,
                                  128u, div_ceil_u32(n_blocks, 4u), n_rows,
                                  &qka, qbufs, 2u, 4);
    if (qrc != 0) return false;
    state->cur_barrier = 1;

    sl.x_va      = x_va;
    sl.x_bytes   = x_bytes;
    sl.K         = K;
    sl.n_rows    = n_rows;
    sl.x_stride  = x_stride;
    sl.q8_stride = y_stride;
    out_y_va     = y_va;
    out_y_bo     = sl.bo;
    out_y_stride = y_stride;
    return true;
}

// Build (or reuse 2-slot LRU cached) GPU 8- or 16-token expert batching plan for ids[n_used, n_tok].
static bool ensure_moe_plan_locked(kiln_device_state * state,
                                   uint64_t ids_va, kiln_gpu_buffer * ids_bo,
                                   uint32_t ids_nb0, uint32_t ids_nb1,
                                   uint32_t n_used, uint32_t n_tok, uint32_t n_expert,
                                   uint64_t & out_tasks_va, kiln_gpu_buffer *& out_tasks_bo,
                                   uint32_t & out_max_tasks, uint32_t batch_sz = 8u,
                                   bool skip_invalid = false) {
    const uint32_t n_pairs    = n_used * n_tok;
    const uint32_t max_tasks  = std::min<uint32_t>(n_expert + 1u, n_pairs) + (n_pairs / batch_sz);
    const uint32_t task_bytes = (batch_sz == 32u) ? 136u : ((batch_sz == 16u) ? 72u : 40u);
    const size_t   req_bytes  = std::max<size_t>(4096u, static_cast<size_t>(max_tasks) * task_bytes);
    const uint32_t n_exp_key  = n_expert | (skip_invalid ? 0x80000000u : 0u);

    for (int s = 0; s < 4; ++s) {
        auto & sl = state->moe_plan[s];
        if (sl.bo && sl.ids_va == ids_va && sl.n_used == n_used &&
            sl.n_tok == n_tok && sl.n_expert == n_exp_key &&
            sl.max_tasks == max_tasks && sl.batch_sz == batch_sz) {
            out_tasks_va  = kiln_gpu_buffer_address(sl.bo);
            out_tasks_bo  = sl.bo;
            out_max_tasks = max_tasks;
            return true;
        }
    }

    int slot_idx = state->moe_plan_lru;
    state->moe_plan_lru = (slot_idx + 1) & 3;
    auto & sl = state->moe_plan[slot_idx];

    if (!sl.bo || sl.sz < req_bytes) {
        ensure_idle_locked(state);
        clear_captured_graphs_locked(state);
        if (sl.bo) {
            kiln_gpu_buffer_free(sl.bo);
            sl.bo = nullptr;
            sl.sz = 0;
        }
        if (kiln_gpu_buffer_alloc(state->gpu, req_bytes, KILN_GPU_HEAP_GTT, &sl.bo) != 0) {
            return false;
        }
        sl.sz     = req_bytes;
        sl.ids_va = 0;
    }

    const uint64_t tva = kiln_gpu_buffer_address(sl.bo);
    ggml_kiln::ka_moe_plan_t pka = {};
    pka.ids_va    = ids_va;
    pka.tasks_va  = tva;
    pka.n_used    = n_used;
    pka.n_tok     = n_tok;
    pka.n_expert  = n_exp_key;
    pka.max_tasks = max_tasks;
    pka.ids_nb0   = ids_nb0;
    pka.ids_nb1   = ids_nb1;
    kiln_gpu_buffer * pbufs[2] = { ids_bo, sl.bo };
    const int pkidx = (batch_sz == 32u) ? state->kernels.moe_plan_t32 :
                      ((batch_sz == 16u) ? state->kernels.moe_plan_t16 : state->kernels.moe_plan_t8);
    const uint32_t plan_wg = (batch_sz == 32u) ? 256u : 64u;
    int prc = launch_async_locked(state, pkidx,
                                  plan_wg, 1u, 1u, &pka, pbufs, 2u, 2);
    if (prc != 0) return false;
    sl.ids_va    = ids_va;
    sl.n_used    = n_used;
    sl.n_tok     = n_tok;
    sl.n_expert  = n_exp_key;
    sl.max_tasks = max_tasks;
    sl.batch_sz  = batch_sz;

    out_tasks_va  = tva;
    out_tasks_bo  = sl.bo;
    out_max_tasks = max_tasks;
    return true;
}

static enum ggml_status dispatch_bitcos_locked(kiln_device_state * state,
                                               const struct ggml_tensor * op,
                                               const struct ggml_tensor * csr_op,
                                               const struct ggml_tensor * out_op) {
    const bool is_id = (op->op == GGML_OP_BITCOS_MUL_MAT_ID);
    const struct ggml_tensor * bitmap     = op->src[0];
    const struct ggml_tensor * signs      = op->src[1];
    const struct ggml_tensor * row_nz_off = op->src[2];
    const struct ggml_tensor * scales     = op->src[3];
    const struct ggml_tensor * x          = op->src[4];
    const struct ggml_tensor * ids        = is_id ? op->src[5] : nullptr;
    const struct ggml_tensor * bias       = is_id ? op->src[6] : op->src[5];

    uint64_t vabm = 0, vasg = 0, vaoff = 0, vasc = 0, vax = 0, vaids = 0, vab = 0, vad = 0;
    kiln_gpu_buffer * bobm = nullptr, * bosg = nullptr, * booff = nullptr, * bosc = nullptr;
    kiln_gpu_buffer * box = nullptr, * boids = nullptr, * bob = nullptr, * bod = nullptr;
    if (!resolve_tensor_va(bitmap, vabm, bobm) || !resolve_tensor_va(signs, vasg, bosg) ||
        !resolve_tensor_va(row_nz_off, vaoff, booff) || !resolve_tensor_va(scales, vasc, bosc) ||
        !resolve_tensor_va(x, vax, box) || !resolve_tensor_va(out_op, vad, bod)) {
        return GGML_STATUS_FAILED;
    }
    if (is_id && !resolve_tensor_va(ids, vaids, boids)) return GGML_STATUS_FAILED;
    if (bias && !resolve_tensor_va(bias, vab, bob)) return GGML_STATUS_FAILED;

    uint64_t varp = 0, vaci = 0, vacv = 0;
    kiln_gpu_buffer * borp = nullptr, * boci = nullptr, * bocv = nullptr;
    bool has_csr = false;
    bool csr_f16 = false;
    if (csr_op && csr_op->src[1]->ne[0] > 0) {
        if (!resolve_tensor_va(csr_op->src[0], varp, borp) ||
            !resolve_tensor_va(csr_op->src[1], vaci, boci) ||
            !resolve_tensor_va(csr_op->src[2], vacv, bocv)) {
            return GGML_STATUS_FAILED;
        }
        has_csr = true;
        csr_f16 = (csr_op->src[2]->type == GGML_TYPE_F16);
    }

    int32_t op_p[2] = { 0, 0 };
    std::memcpy(op_p, op->op_params, sizeof(op_p));
    const uint32_t d_in     = static_cast<uint32_t>(op_p[0]);
    const uint32_t d_out    = static_cast<uint32_t>(out_op->ne[0]);
    const uint32_t n_used   = is_id ? static_cast<uint32_t>(out_op->ne[1]) : 1u;
    const uint32_t n_tok    = is_id ? static_cast<uint32_t>(out_op->ne[2]) : static_cast<uint32_t>(out_op->ne[1]);
    const uint32_t n_expert = is_id ? static_cast<uint32_t>(bitmap->ne[2]) : 1u;
    if (d_out == 0u || n_used == 0u || n_tok == 0u) return GGML_STATUS_SUCCESS;

    const bool per_row_scale = (scales->ne[0] == static_cast<int64_t>(d_out));
    const bool scale_f16     = (scales->type == GGML_TYPE_F16);
    const bool has_bias      = (bias != nullptr);
    const bool bias_f16      = has_bias && (bias->type == GGML_TYPE_F16);

    ggml_kiln::ka_bitcos_t ka = {};
    ka.bm_va        = vabm;
    ka.sg_va        = vasg;
    ka.off_va       = vaoff;
    ka.sc_va        = vasc;
    ka.x_va         = vax;
    ka.ids_va       = vaids;
    ka.b_va         = vab;
    ka.dst_va       = vad;
    ka.rp_va        = varp;
    ka.ci_va        = vaci;
    ka.cv_va        = vacv;
    ka.d_out        = d_out;
    ka.d_in         = d_in;
    ka.bm_row_bytes = (d_in + 7u) >> 3;
    ka.sg_bytes     = static_cast<uint32_t>(ggml_nbytes(signs));
    ka.flags        = (is_id ? 1u : 0u) | (per_row_scale ? 2u : 0u) | (scale_f16 ? 4u : 0u) |
                      (has_bias ? 8u : 0u) | (bias_f16 ? 16u : 0u) |
                      (has_csr ? 32u : 0u) | (csr_f16 ? 64u : 0u);
    ka.n_used       = n_used;
    ka.n_x          = is_id ? static_cast<uint32_t>(x->ne[1]) : 1u;
    ka.n_expert     = n_expert;
    ka.bm_nb1       = static_cast<uint32_t>(bitmap->nb[1]);
    ka.bm_nb2       = is_id ? static_cast<uint32_t>(bitmap->nb[2]) : 0u;
    ka.sc_nb1       = is_id ? static_cast<uint32_t>(scales->nb[1]) : 0u;
    ka.b_nb1        = (has_bias && is_id) ? static_cast<uint32_t>(bias->nb[1]) : 0u;
    ka.x_nb1        = static_cast<uint32_t>(x->nb[1]);
    ka.x_nb2        = is_id ? static_cast<uint32_t>(x->nb[2]) : 0u;
    ka.ids_nb0      = is_id ? static_cast<uint32_t>(ids->nb[0]) : 0u;
    ka.ids_nb1      = is_id ? static_cast<uint32_t>(ids->nb[1]) : 0u;
    ka.dst_nb1      = is_id ? static_cast<uint32_t>(out_op->nb[1]) : 0u;
    ka.dst_nb2      = is_id ? static_cast<uint32_t>(out_op->nb[2]) : static_cast<uint32_t>(out_op->nb[1]);

    kiln_gpu_buffer * bufs[12] = { bobm, bosg, booff, bosc, box, bod, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
    uint32_t nbufs = 6u;
    if (boids) bufs[nbufs++] = boids;
    if (bob)   bufs[nbufs++] = bob;
    if (has_csr) {
        bufs[nbufs++] = borp;
        bufs[nbufs++] = boci;
        bufs[nbufs++] = bocv;
    }

    if (!state->is_gfx12 && is_id && n_tok >= 4u && n_expert <= 1024u && n_used <= 256u) {
        uint64_t tva = 0;
        kiln_gpu_buffer * tbo = nullptr;
        uint32_t max_tasks = 0;
        if (ensure_moe_plan_locked(state, vaids, boids, ka.ids_nb0, ka.ids_nb1,
                                   n_used, n_tok, n_expert, tva, tbo, max_tasks, 32u)) {
            ka.ids_va = tva;
            bufs[nbufs++] = tbo;
            int rc = launch_async_locked(state, state->kernels.bitcos_mul_mat_id_wmma,
                                         128u, div_ceil_u32(d_out, 64u), 1u,
                                         &ka, bufs, nbufs, 2, max_tasks);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    int rc = launch_async_locked(state, state->kernels.bitcos_mul_mat_f32,
                                 256u, div_ceil_u32(d_out, 32u), n_used,
                                 &ka, bufs, nbufs, 4, n_tok);
    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static enum ggml_status dispatch_qtip_locked(kiln_device_state * state,
                                             const struct ggml_tensor * op,
                                             const struct ggml_tensor * csr_op,
                                             const struct ggml_tensor * out_op) {
    const bool is_id = (op->op == GGML_OP_QTIP_MUL_MAT_ID);
    const struct ggml_tensor * packed = op->src[0];
    const struct ggml_tensor * scales = op->src[1];
    const struct ggml_tensor * inits  = op->src[2];
    const struct ggml_tensor * cb     = op->src[3];
    const struct ggml_tensor * x      = op->src[4];
    const struct ggml_tensor * ids    = is_id ? op->src[5] : nullptr;

    uint64_t vap = 0, vas = 0, vai = 0, vacb = 0, vax = 0, vaids = 0, vad = 0;
    kiln_gpu_buffer * bop = nullptr, * bos = nullptr, * boi = nullptr;
    kiln_gpu_buffer * bocb = nullptr, * box = nullptr, * boids = nullptr, * bod = nullptr;
    if (!resolve_tensor_va(packed, vap, bop) || !resolve_tensor_va(scales, vas, bos) ||
        !resolve_tensor_va(inits,  vai, boi) || !resolve_tensor_va(cb,     vacb, bocb) ||
        !resolve_tensor_va(x,      vax, box) || !resolve_tensor_va(out_op, vad, bod)) {
        return GGML_STATUS_FAILED;
    }
    if (is_id && !resolve_tensor_va(ids, vaids, boids)) return GGML_STATUS_FAILED;

    uint64_t varp = 0, vaci = 0, vacv = 0;
    kiln_gpu_buffer * borp = nullptr, * boci = nullptr, * bocv = nullptr;
    bool has_csr = false;
    bool csr_f16 = false;
    if (csr_op) {
        if (!resolve_tensor_va(csr_op->src[0], varp, borp) ||
            !resolve_tensor_va(csr_op->src[1], vaci, boci) ||
            !resolve_tensor_va(csr_op->src[2], vacv, bocv)) {
            return GGML_STATUS_FAILED;
        }
        has_csr = true;
        csr_f16 = (csr_op->src[2]->type == GGML_TYPE_F16);
    }

    int32_t op_p[4] = { 0, 0, 0, 0 };
    std::memcpy(op_p, op->op_params, sizeof(op_p));
    const uint32_t d_in       = static_cast<uint32_t>(op_p[0]);
    const uint32_t L          = static_cast<uint32_t>(op_p[1]);
    const uint32_t R          = static_cast<uint32_t>(op_p[2]);
    const uint32_t group_size = static_cast<uint32_t>(op_p[3]);
    const uint32_t d_out      = static_cast<uint32_t>(out_op->ne[0]);
    const uint32_t n_used     = is_id ? static_cast<uint32_t>(out_op->ne[1]) : 1u;
    const uint32_t n_tok      = is_id ? static_cast<uint32_t>(out_op->ne[2]) : static_cast<uint32_t>(out_op->ne[1]);
    const uint32_t n_expert   = is_id ? static_cast<uint32_t>(packed->ne[2]) : 1u;
    if (d_out == 0u || n_used == 0u || n_tok == 0u) return GGML_STATUS_SUCCESS;

    const uint32_t vpw = (R == 4u) ? 8u : 16u;
    const uint32_t n_words = d_in / vpw;
    const uint32_t wpg = group_size / vpw;
    uint32_t wpg_shift = 0u;
    while ((1u << wpg_shift) < wpg) ++wpg_shift;

    ggml_kiln::ka_qtip_fast_t ka = {};
    ka.p_va       = vap;
    ka.s_va       = vas;
    ka.i_va       = vai;
    ka.cb_va      = vacb;
    ka.x_va       = vax;
    ka.ids_va     = vaids;
    ka.dst_va     = vad;
    ka.d_out      = d_out;
    ka.n_words    = n_words;
    ka.wpg_shift  = wpg_shift;
    ka.wpg_mask   = wpg - 1u;
    ka.cb_size    = 1u << L;
    ka.state_mask = (1u << L) - 1u;
    ka.flags      = (is_id ? 1u : 0u) | (L <= 10u ? 2u : 0u) |
                    (has_csr ? 4u : 0u) | (csr_f16 ? 8u : 0u);
    ka.n_expert   = n_expert;
    ka.n_x        = is_id ? static_cast<uint32_t>(x->ne[1]) : 1u;
    ka.p_nb1      = static_cast<uint32_t>(packed->nb[1]);
    ka.p_nb2      = is_id ? static_cast<uint32_t>(packed->nb[2]) : 0u;
    ka.s_nb1      = static_cast<uint32_t>(scales->nb[1]);
    ka.s_nb2      = is_id ? static_cast<uint32_t>(scales->nb[2]) : 0u;
    ka.i_nb1      = static_cast<uint32_t>(inits->nb[1]);
    ka.i_nb2      = is_id ? static_cast<uint32_t>(inits->nb[2]) : 0u;
    ka.x_nb1      = static_cast<uint32_t>(x->nb[1]);
    ka.x_nb2      = is_id ? static_cast<uint32_t>(x->nb[2]) : 0u;
    ka.ids_nb0    = is_id ? static_cast<uint32_t>(ids->nb[0]) : 0u;
    ka.ids_nb1    = is_id ? static_cast<uint32_t>(ids->nb[1]) : 0u;
    ka.dst_nb1    = is_id ? static_cast<uint32_t>(out_op->nb[1]) : 0u;
    ka.dst_nb2    = is_id ? static_cast<uint32_t>(out_op->nb[2]) : static_cast<uint32_t>(out_op->nb[1]);
    ka.rp_va      = varp;
    ka.ci_va      = vaci;
    ka.cv_va      = vacv;

    kiln_gpu_buffer * bufs[11] = { bop, bos, boi, bocb, box, bod, nullptr, nullptr, nullptr, nullptr, nullptr };
    uint32_t nbufs = 6u;
    if (boids) bufs[nbufs++] = boids;
    if (has_csr) {
        bufs[nbufs++] = borp;
        bufs[nbufs++] = boci;
        bufs[nbufs++] = bocv;
    }

    static const bool disable_qtip_wmma = (std::getenv("GGML_KILN_DISABLE_WMMA") != nullptr);
    if (is_id && !disable_qtip_wmma && R == 2u && L <= 10u && (n_words % 4u) == 0u &&
        n_tok >= 8u && n_expert <= 1024u && n_used <= 256u) {
        uint64_t tva = 0;
        kiln_gpu_buffer * tbo = nullptr;
        uint32_t max_tasks = 0;
        if (ensure_moe_plan_locked(state, vaids, boids, ka.ids_nb0, ka.ids_nb1,
                                   n_used, n_tok, n_expert, tva, tbo, max_tasks, 32u)) {
            ka.ids_va = tva;
            bufs[nbufs++] = tbo;
            int rc = launch_async_locked(state, state->kernels.qtip_mul_mat_r2_id_wmma,
                                         128u, div_ceil_u32(d_out, 64u), 1u,
                                         &ka, bufs, nbufs, 2, max_tasks);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }
    if (!is_id && !disable_qtip_wmma && R == 2u && L <= 10u && (n_words % 4u) == 0u && n_tok >= 4u) {
        ka.pad0  = n_tok;
        ka.x_nb1 = 0u;
        ka.x_nb2 = static_cast<uint32_t>(x->nb[1]);
        if (state->is_gfx12 && n_tok >= 33u) {
            int rc = launch_async_locked(state, state->kernels.qtip_mul_mat_r2_wmma_m64,
                                         128u, div_ceil_u32(d_out, 64u), 1u,
                                         &ka, bufs, nbufs, 2, div_ceil_u32(n_tok, 64u));
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
        int rc = launch_async_locked(state, state->kernels.qtip_mul_mat_r2_id_wmma,
                                     128u, div_ceil_u32(d_out, 64u), 1u,
                                     &ka, bufs, nbufs, 2, div_ceil_u32(n_tok, 32u));
        return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }
    if (is_id && n_tok >= 8u && n_expert <= 1024u && n_used <= 256u) {
        uint64_t tva = 0;
        kiln_gpu_buffer * tbo = nullptr;
        uint32_t max_tasks = 0;
        if (ensure_moe_plan_locked(state, vaids, boids, ka.ids_nb0, ka.ids_nb1,
                                   n_used, n_tok, n_expert, tva, tbo, max_tasks)) {
            ka.ids_va = tva;
            bufs[nbufs++] = tbo;
            int kidx = (R == 4u) ? state->kernels.qtip_mul_mat_r4_id_t8 : state->kernels.qtip_mul_mat_r2_id_t8;
            int rc = launch_async_locked(state, kidx, 128u, div_ceil_u32(d_out, 8u), 1u,
                                         &ka, bufs, nbufs, 2, max_tasks);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }
    if (!is_id && !has_csr && n_tok >= 4u) {
        ka.pad0 = n_tok;
        int kidx = (R == 4u) ? state->kernels.qtip_mul_mat_r4_t8 : state->kernels.qtip_mul_mat_r2_t8;
        int rc = launch_async_locked(state, kidx, 128u, div_ceil_u32(d_out, 8u), 1u,
                                     &ka, bufs, nbufs, 2, div_ceil_u32(n_tok, 8u));
        return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }
    int kidx = (R == 4u) ? state->kernels.qtip_mul_mat_r4 : state->kernels.qtip_mul_mat_r2;
    int rc = launch_async_locked(state, kidx, 128u, div_ceil_u32(d_out, 16u), n_used,
                                 &ka, bufs, nbufs, 4, n_tok);
    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static enum ggml_status dispatch_flute_locked(kiln_device_state * state,
                                              const struct ggml_tensor * op,
                                              const struct ggml_tensor * csr_op,
                                              const struct ggml_tensor * out_op) {
    const bool is_id = (op->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID);
    const struct ggml_tensor * packed = op->src[0];
    const struct ggml_tensor * scales = op->src[1];
    const struct ggml_tensor * lut    = op->src[2];
    const struct ggml_tensor * x      = op->src[3];
    const struct ggml_tensor * ids    = is_id ? op->src[4] : nullptr;
    const struct ggml_tensor * l1     = is_id ? op->src[5] : op->src[4];
    const struct ggml_tensor * l2     = is_id ? op->src[6] : op->src[5];

    uint64_t vap = 0, vas = 0, valut = 0, vax = 0, vaids = 0, val1 = 0, val2 = 0, vad = 0;
    kiln_gpu_buffer * bop = nullptr, * bos = nullptr, * bolut = nullptr, * box = nullptr;
    kiln_gpu_buffer * boids = nullptr, * bol1 = nullptr, * bol2 = nullptr, * bod = nullptr;
    if (!resolve_tensor_va(packed, vap, bop) || !resolve_tensor_va(scales, vas, bos) ||
        !resolve_tensor_va(lut,    valut, bolut) || !resolve_tensor_va(x, vax, box) ||
        !resolve_tensor_va(out_op, vad, bod)) {
        return GGML_STATUS_FAILED;
    }
    if (is_id && !resolve_tensor_va(ids, vaids, boids)) return GGML_STATUS_FAILED;

    uint64_t varp = 0, vaci = 0, vacv = 0;
    kiln_gpu_buffer * borp = nullptr, * boci = nullptr, * bocv = nullptr;
    bool has_csr = false;
    bool csr_f16 = false;
    if (csr_op) {
        if (!resolve_tensor_va(csr_op->src[0], varp, borp) ||
            !resolve_tensor_va(csr_op->src[1], vaci, boci) ||
            !resolve_tensor_va(csr_op->src[2], vacv, bocv)) {
            return GGML_STATUS_FAILED;
        }
        has_csr = true;
        csr_f16 = (csr_op->src[2]->type == GGML_TYPE_F16);
    }

    int32_t op_p[3] = { 0, 0, 0 };
    std::memcpy(op_p, op->op_params, sizeof(op_p));
    const uint32_t bits       = static_cast<uint32_t>(op_p[0]);
    const uint32_t group_size = static_cast<uint32_t>(op_p[1]);
    const uint32_t rank       = static_cast<uint32_t>(op_p[2]);
    const uint32_t d_in       = static_cast<uint32_t>(x->ne[0]);
    const uint32_t d_out      = static_cast<uint32_t>(out_op->ne[0]);
    const uint32_t n_used     = is_id ? static_cast<uint32_t>(out_op->ne[1]) : 1u;
    const uint32_t n_tok      = is_id ? static_cast<uint32_t>(out_op->ne[2]) : static_cast<uint32_t>(out_op->ne[1]);
    const uint32_t n_expert   = is_id ? static_cast<uint32_t>(packed->ne[2]) : 1u;
    if (d_out == 0u || n_used == 0u || n_tok == 0u) return GGML_STATUS_SUCCESS;

    const bool is_4bit  = (bits == 4u);
    const bool has_svdq = (rank > 0u && l1 != nullptr && l2 != nullptr);
    uint64_t vaz = 0;
    kiln_gpu_buffer * boz = nullptr;
    if (has_svdq) {
        if (!resolve_tensor_va(l1, val1, bol1) || !resolve_tensor_va(l2, val2, bol2)) {
            return GGML_STATUS_FAILED;
        }
        const size_t z_bytes = std::max<size_t>(4096u, static_cast<size_t>(n_used) * n_tok * rank * sizeof(float));
        if (!state->svdq_z_bo || state->svdq_z_sz < z_bytes) {
            ensure_idle_locked(state);
            clear_captured_graphs_locked(state);
            if (state->svdq_z_bo) {
                kiln_gpu_buffer_free(state->svdq_z_bo);
                state->svdq_z_bo = nullptr;
                state->svdq_z_sz = 0;
            }
            if (kiln_gpu_buffer_alloc(state->gpu, z_bytes, KILN_GPU_HEAP_GTT, &state->svdq_z_bo) != 0) {
                return GGML_STATUS_FAILED;
            }
            state->svdq_z_sz = z_bytes;
        }
        boz = state->svdq_z_bo;
        vaz = kiln_gpu_buffer_address(boz);

        ggml_kiln::ka_svdquant_l2_t l2_ka = {};
        l2_ka.x_va     = vax;
        l2_ka.l2_va    = val2;
        l2_ka.ids_va   = vaids;
        l2_ka.z_va     = vaz;
        l2_ka.d_in     = d_in;
        l2_ka.rank     = rank;
        l2_ka.n_used   = n_used;
        l2_ka.n_expert = n_expert;
        l2_ka.n_x      = is_id ? static_cast<uint32_t>(x->ne[1]) : 1u;
        l2_ka.is_id    = is_id ? 1u : 0u;
        l2_ka.x_nb1    = static_cast<uint32_t>(x->nb[1]);
        l2_ka.x_nb2    = is_id ? static_cast<uint32_t>(x->nb[2]) : 0u;
        l2_ka.l2_nb1   = static_cast<uint32_t>(l2->nb[1]);
        l2_ka.l2_nb2   = is_id ? static_cast<uint32_t>(l2->nb[2]) : 0u;
        l2_ka.ids_nb0  = is_id ? static_cast<uint32_t>(ids->nb[0]) : 0u;
        l2_ka.ids_nb1  = is_id ? static_cast<uint32_t>(ids->nb[1]) : 0u;
        kiln_gpu_buffer * l2_bufs[4] = { box, bol2, boz, boids };
        int rc_l2 = launch_async_locked(state, state->kernels.svdquant_l2_f32,
                                        32u, rank, n_used, &l2_ka, l2_bufs, is_id ? 4u : 3u, 1, n_tok);
        if (rc_l2 != 0) return GGML_STATUS_FAILED;
    }

    const uint32_t vpw = is_4bit ? 8u : 16u;
    const uint32_t wpg = group_size / vpw;
    uint32_t wpg_shift = 0u;
    while ((1u << wpg_shift) < wpg) ++wpg_shift;

    ggml_kiln::ka_flute_fast_t ka = {};
    ka.p_va      = vap;
    ka.s_va      = vas;
    ka.lut_va    = valut;
    ka.x_va      = vax;
    ka.ids_va    = vaids;
    ka.l1_va     = val1;
    ka.z_va      = vaz;
    ka.dst_va    = vad;
    ka.d_out     = d_out;
    ka.n_words   = d_in / vpw;
    ka.wpg_shift = wpg_shift;
    ka.flags     = (is_4bit ? 1u : 0u) | (is_id ? 2u : 0u) |
                   (has_csr ? 4u : 0u) | (csr_f16 ? 8u : 0u);
    ka.rank      = has_svdq ? rank : 0u;
    ka.n_used    = n_used;
    ka.n_expert  = n_expert;
    ka.n_x       = is_id ? static_cast<uint32_t>(x->ne[1]) : 1u;
    ka.p_nb1     = static_cast<uint32_t>(packed->nb[1]);
    ka.p_nb2     = is_id ? static_cast<uint32_t>(packed->nb[2]) : 0u;
    ka.s_nb1     = static_cast<uint32_t>(scales->nb[1]);
    ka.s_nb2     = is_id ? static_cast<uint32_t>(scales->nb[2]) : 0u;
    ka.x_nb1     = static_cast<uint32_t>(x->nb[1]);
    ka.x_nb2     = is_id ? static_cast<uint32_t>(x->nb[2]) : 0u;
    ka.ids_nb0   = is_id ? static_cast<uint32_t>(ids->nb[0]) : 0u;
    ka.ids_nb1   = is_id ? static_cast<uint32_t>(ids->nb[1]) : 0u;
    ka.l1_nb1    = has_svdq ? static_cast<uint32_t>(l1->nb[1]) : 0u;
    ka.l1_nb2    = (has_svdq && is_id) ? static_cast<uint32_t>(l1->nb[2]) : 0u;
    ka.dst_nb1   = is_id ? static_cast<uint32_t>(out_op->nb[1]) : 0u;
    ka.dst_nb2   = is_id ? static_cast<uint32_t>(out_op->nb[2]) : static_cast<uint32_t>(out_op->nb[1]);
    ka.rp_va     = varp;
    ka.ci_va     = vaci;
    ka.cv_va     = vacv;

    kiln_gpu_buffer * bufs[12] = { bop, bos, bolut, box, bod, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
    uint32_t nbufs = 5u;
    if (boids) bufs[nbufs++] = boids;
    if (bol1)  bufs[nbufs++] = bol1;
    if (boz)   bufs[nbufs++] = boz;
    if (has_csr) {
        bufs[nbufs++] = borp;
        bufs[nbufs++] = boci;
        bufs[nbufs++] = bocv;
    }

    static const bool enable_flute_wmma = (std::getenv("GGML_KILN_FLUTE_WMMA") == nullptr ||
                                           std::getenv("GGML_KILN_FLUTE_WMMA")[0] != '0');
    if (is_id && is_4bit && enable_flute_wmma && n_tok >= 8u &&
        (ka.n_words & 1u) == 0u && (ka.rank % 16u) == 0u &&
        n_expert <= 1024u && n_used <= 256u) {
        uint64_t tva = 0;
        kiln_gpu_buffer * tbo = nullptr;
        uint32_t max_tasks = 0;
        if (ensure_moe_plan_locked(state, vaids, boids, ka.ids_nb0, ka.ids_nb1,
                                   n_used, n_tok, n_expert, tva, tbo, max_tasks, 32u)) {
            ka.ids_va = tva;
            bufs[nbufs++] = tbo;
            int rc = launch_async_locked(state, state->kernels.flute_lut_mul_mat_id_wmma,
                                         128u, div_ceil_u32(d_out, 64u), 1u,
                                         &ka, bufs, nbufs, 2, max_tasks);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }
    if (!is_id && is_4bit && enable_flute_wmma && (n_tok >= 8u || (has_csr && n_tok >= 4u)) &&
        (ka.n_words & 1u) == 0u && (ka.rank % 16u) == 0u) {
        ka.n_x   = n_tok;
        ka.x_nb1 = 0u;
        ka.x_nb2 = static_cast<uint32_t>(x->nb[1]);
        if (state->is_gfx12 && n_tok >= 33u) {
            int rc = launch_async_locked(state, state->kernels.flute_lut_mul_mat_wmma_m64,
                                         128u, div_ceil_u32(d_out, 64u), 1u,
                                         &ka, bufs, nbufs, 2, div_ceil_u32(n_tok, 64u));
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
        int rc = launch_async_locked(state, state->kernels.flute_lut_mul_mat_id_wmma,
                                     128u, div_ceil_u32(d_out, 64u), 1u,
                                     &ka, bufs, nbufs, 2, div_ceil_u32(n_tok, 32u));
        return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }
    if (is_id && n_tok >= 8u && n_expert <= 1024u && n_used <= 256u) {
        uint64_t tva = 0;
        kiln_gpu_buffer * tbo = nullptr;
        uint32_t max_tasks = 0;
        if (ensure_moe_plan_locked(state, vaids, boids, ka.ids_nb0, ka.ids_nb1,
                                   n_used, n_tok, n_expert, tva, tbo, max_tasks)) {
            ka.ids_va = tva;
            bufs[nbufs++] = tbo;
            int rc = launch_async_locked(state, state->kernels.flute_lut_mul_mat_id_t8,
                                         128u, div_ceil_u32(d_out, 8u), 1u,
                                         &ka, bufs, nbufs, 2, max_tasks);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }
    if (!is_id && !has_csr && n_tok >= 4u) {
        ka.n_x = n_tok;
        int rc = launch_async_locked(state, state->kernels.flute_lut_mul_mat_t8,
                                     128u, div_ceil_u32(d_out, 8u), 1u,
                                     &ka, bufs, nbufs, 2, div_ceil_u32(n_tok, 8u));
        return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }
    const int b = has_svdq ? 2 : 4;
    int rc = launch_async_locked(state, state->kernels.flute_lut_mul_mat,
                                 128u, div_ceil_u32(d_out, 16u), n_used,
                                 &ka, bufs, nbufs, b, n_tok);
    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static enum ggml_status compute_node_locked(kiln_device_state * state, struct ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return GGML_STATUS_SUCCESS;

        case GGML_OP_MUL_MAT: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            uint64_t va0 = 0, va1 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bo1 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) ||
                !resolve_tensor_va(src1, va1, bo1) ||
                !resolve_tensor_va(op,   vad, bod)) {
                return GGML_STATUS_FAILED;
            }

            const uint32_t K = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t N = static_cast<uint32_t>(op->ne[0]);
            uint32_t M = static_cast<uint32_t>(op->ne[1]);
            uint32_t ne2_eff = static_cast<uint32_t>(op->ne[2]);
            if (N == 0 || M == 0) {
                return GGML_STATUS_SUCCESS;
            }
            // Flatten broadcast ne2 into M when src0 is 2D and src1/op are contiguous across dim 1->2
            // (e.g., Inkling2 BlockAttnRes scores [n_q, n_blocks, 512] -> [n_q, n_blocks*512], hitting WMMA!).
            if (N >= 16u && src0->ne[2] == 1 && src0->ne[3] == 1 &&
                op->ne[2] > 1 && op->ne[3] == 1 &&
                src1->nb[2] == static_cast<size_t>(src1->ne[1]) * src1->nb[1] &&
                op->nb[2]   == static_cast<size_t>(op->ne[1])   * op->nb[1] &&
                static_cast<uint64_t>(M) * ne2_eff <= 65535ULL) {
                M *= ne2_eff;
                ne2_eff = 1u;
            }
            const int64_t r2 = static_cast<int64_t>(ne2_eff) / src0->ne[2];
            const int64_t r3 = op->ne[3] / src0->ne[3];
            kiln_gpu_buffer * bufs[3] = { bo0, bo1, bod };

            // Fast path for tiny K (<= 16), tiny N (<= 8), large M (>= 64) F32 batched matmuls
            // (e.g. Inkling2 BlockAttnRes weighted sums [K=2..5, N=1..4, M=2304, ne2=512]).
            if (src0->type == GGML_TYPE_F32 && K <= 16u && N <= 8u && M >= 64u &&
                fits_g12_yz(ne2_eff, state->is_gfx12) &&
                fits_u32_size(src0->nb[2]) && fits_u32_size(src1->nb[2]) &&
                fits_u32_size(op->nb[2]) && fits_u32(r2) && r2 >= 1) {
                int barrier = 4;
                for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                    ggml_kiln::ka_mul_mat_vec4_t ka = {};
                    ka.src0_va = va0 + static_cast<uint64_t>(i3 / r3) * src0->nb[3];
                    ka.src1_va = va1 + static_cast<uint64_t>(i3) * src1->nb[3];
                    ka.dst_va  = vad + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.K       = K;
                    ka.N       = N;
                    ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb11    = static_cast<uint32_t>(src1->nb[1]);
                    ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                    ka.pad     = M;
                    ka.nb02    = static_cast<uint32_t>(src0->nb[2]);
                    ka.nb12    = static_cast<uint32_t>(src1->nb[2]);
                    ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                    ka.r2      = static_cast<uint32_t>(r2);
                    int rc = launch_async_locked(state, state->kernels.mul_mat_small_kn_f32,
                                                 64u, div_ceil_u32(M, 64u), 1u,
                                                 &ka, bufs, 3u, barrier, ne2_eff);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                }
                return GGML_STATUS_SUCCESS;
            }

            // Prefer GFX11 WMMA 64x64x16 Matrix Core GEMM for prefill / batched matmuls (K % 16 == 0).
            static const bool disable_wmma = (std::getenv("GGML_KILN_DISABLE_WMMA") != nullptr);
            static const bool wmma_f32     = (std::getenv("GGML_KILN_WMMA_F32") == nullptr ||
                                              std::getenv("GGML_KILN_WMMA_F32")[0] != '0');
            int tile_kidx = -1;
            uint32_t tile_wg = 256u;
            bool tile_is_m16 = false;
            if (!disable_wmma &&
                ((M >= 9u && (N >= 16u || M >= 16u)) ||
                 (M >= 8u && src0->type != GGML_TYPE_Q6_K && (N >= 16u || M >= 16u)) ||
                 (M >= 6u && src0->type == GGML_TYPE_Q8_0 && N >= 2048u) ||
                 (state->is_gfx12 && M >= 4u && M <= 16u && src0->type == GGML_TYPE_Q8_0 && N >= 1024u)) &&
                (K % 16u) == 0u) {
                const bool use_m16 = state->is_gfx12 && M <= 16u;
                switch (src0->type) {
                    case GGML_TYPE_F32:
                        if (wmma_f32 && !ggml_mul_mat_get_exact(op) &&
                            static_cast<enum ggml_prec>(ggml_get_op_params_i32(op, 0)) != GGML_PREC_F32) {
                            tile_kidx = state->kernels.mul_mat_wmma_f32;
                        }
                        break;
                    case GGML_TYPE_F16:
                        if (use_m16 && state->kernels.mul_mat_wmma_f16_m16 >= 0) {
                            tile_kidx = state->kernels.mul_mat_wmma_f16_m16;
                            tile_is_m16 = true;
                        } else {
                            tile_kidx = state->kernels.mul_mat_wmma_f16;
                        }
                        break;
                    case GGML_TYPE_BF16:
                        if (use_m16 && state->kernels.mul_mat_wmma_bf16_m16 >= 0) {
                            tile_kidx = state->kernels.mul_mat_wmma_bf16_m16;
                            tile_is_m16 = true;
                        } else {
                            tile_kidx = state->kernels.mul_mat_wmma_bf16;
                        }
                        break;
                    case GGML_TYPE_Q8_0:
                        if ((K % 32u) == 0u) {
                            if (use_m16 && state->kernels.mul_mat_wmma_q8_0_m16 >= 0) {
                                tile_kidx = state->kernels.mul_mat_wmma_q8_0_m16;
                                tile_is_m16 = true;
                            } else {
                                tile_kidx = state->kernels.mul_mat_wmma_q8_0;
                            }
                        }
                        break;
                    case GGML_TYPE_Q4_K:
                        if ((K % 256u) == 0u) tile_kidx = state->kernels.mul_mat_wmma_q4_K;
                        break;
                    case GGML_TYPE_PQ4_1:
                        if ((K % 128u) == 0u && op->ne[2] == 1 && op->ne[3] == 1) tile_kidx = state->kernels.mul_mat_wmma_pq4_1;
                        break;
                    case GGML_TYPE_Q6_K:
                        if ((K % 256u) == 0u) tile_kidx = state->kernels.mul_mat_wmma_q6_K;
                        break;
                    default: break;
                }
                if (tile_kidx >= 0) {
                    tile_wg = tile_is_m16 ? 64u : 128u;
                }
            }
            if (tile_kidx < 0 && M >= 8u && (N >= 16u || M >= 16u) && (K % 4u) == 0u) {
                switch (src0->type) {
                    case GGML_TYPE_F32:  tile_kidx = state->kernels.mul_mat_tile64_f32;  break;
                    case GGML_TYPE_F16:  tile_kidx = state->kernels.mul_mat_tile64_f16;  break;
                    case GGML_TYPE_BF16: tile_kidx = state->kernels.mul_mat_tile64_bf16; break;
                    case GGML_TYPE_Q8_0:
                        if ((K % 32u) == 0u) tile_kidx = state->kernels.mul_mat_tile64_q8_0;
                        break;
                    default: break;
                }
                tile_wg = 256u;
            }

            // Dense MXFP4 WMMA (K % 32 == 0, M >= 8, 2D)
            if (!disable_wmma && src0->type == GGML_TYPE_MXFP4 && M >= 8u && (K % 32u) == 0u &&
                ne2_eff == 1u && op->ne[3] == 1) {
                ggml_kiln::ka_mul_mat_id_t ka = {};
                ka.src0_va  = va0;
                ka.src1_va  = va1;
                ka.dst_va   = vad;
                ka.K        = K;
                ka.N        = N;
                ka.n_expert = 0u; // dense mode
                ka.n_x      = 1u;
                ka.nb01     = static_cast<uint32_t>(src0->nb[1]);
                ka.nb12     = static_cast<uint32_t>(src1->nb[1]);
                ka.ids_nb0  = M;
                ka.dst_nb2  = static_cast<uint32_t>(op->nb[1]);
                kiln_gpu_buffer * mx_bufs[3] = { bo0, bo1, bod };
                int rc = launch_async_locked(state, state->kernels.mul_mat_id_wmma_mxfp4_t32,
                                             128u, div_ceil_u32(N, 64u), 1u,
                                             &ka, mx_bufs, 3u, 2, div_ceil_u32(M, 32u));
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }

            if (tile_kidx >= 0) {
                uint32_t wmma_nb11 = static_cast<uint32_t>(src1->nb[1]);
                if (tile_kidx == state->kernels.mul_mat_wmma_pq4_1) {
                    uint64_t fw_va = 0; kiln_gpu_buffer * fw_bo = nullptr; uint32_t fw_st = 0;
                    if (!ensure_fwht_f32_locked(state, va1, bo1, K, M, static_cast<uint32_t>(src1->nb[1]), fw_va, fw_bo, fw_st)) {
                        return GGML_STATUS_FAILED;
                    }
                    va1 = fw_va; bo1 = fw_bo; bufs[1] = fw_bo; wmma_nb11 = fw_st;
                }
                // Prefill WMMA/tile64 kernels skip per-load glc/dlc for full GL1 tile reuse,
                // so emit barrier=2 (acquire_scope=1) on the first tile dispatch for full coherence.
                int barrier = 2;
                const uint32_t gn = div_ceil_u32(N, tile_is_m16 ? 32u : 64u);
                const uint32_t gm = div_ceil_u32(M, tile_is_m16 ? 16u : 64u);
                const uint32_t gx = (tile_wg <= 128u) ? gm : gn;
                const uint32_t gy = (tile_wg <= 128u) ? gn : gm;
                const uint32_t ne2 = ne2_eff;
                const uint32_t ne3 = static_cast<uint32_t>(op->ne[3]);
                const bool can_3d = (ne2 > 0u) && (src0->ne[2] == 1 || src0->ne[2] == static_cast<int64_t>(ne2)) &&
                                    fits_u32_size(src0->nb[2]) && fits_u32_size(src1->nb[2]) && fits_u32_size(op->nb[2]);
                const bool can_gqa_3d = !can_3d && (ne2 > 0u) && (r2 > 1) && (ne2 <= 65535u) &&
                                        (static_cast<int64_t>(ne2) == src0->ne[2] * r2) &&
                                        fits_u32_size(src0->nb[2]) && fits_u32_size(src1->nb[2]) && fits_u32_size(op->nb[2]) &&
                                        fits_u32_size(static_cast<uint64_t>(r2) * src1->nb[2]) &&
                                        fits_u32_size(static_cast<uint64_t>(r2) * op->nb[2]);
                const bool can_4d = can_3d && ne3 > 1u && (static_cast<uint64_t>(ne2) * ne3 <= 65535u) &&
                                    (src0->ne[3] == 1 || src0->ne[3] == op->ne[3]) &&
                                    fits_u32_size(src0->nb[3]) && fits_u32_size(src1->nb[3]) && fits_u32_size(op->nb[3]);
                if (can_4d) {
                    ggml_kiln::ka_mul_mat_tile64_t ka = {};
                    ka.src0_va = va0;
                    ka.src1_va = va1;
                    ka.dst_va  = vad;
                    ka.K       = K;
                    ka.N       = N;
                    ka.M       = M;
                    ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb11    = wmma_nb11;
                    ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                    ka.nb02    = (src0->ne[2] == 1) ? 0u : static_cast<uint32_t>(src0->nb[2]);
                    ka.nb12    = static_cast<uint32_t>(src1->nb[2]);
                    ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                    ka.ne2     = ne2;
                    ka.nb03    = (src0->ne[3] == 1) ? 0u : static_cast<uint32_t>(src0->nb[3]);
                    ka.nb13    = static_cast<uint32_t>(src1->nb[3]);
                    ka.nb3     = static_cast<uint32_t>(op->nb[3]);
                    int rc = launch_async_locked(state, tile_kidx, tile_wg, gx, gy, &ka, bufs, 3u, barrier, ne2 * ne3);
                    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                }
                for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                    if (can_gqa_3d) {
                        ggml_kiln::ka_mul_mat_tile64_t ka = {};
                        ka.src0_va = va0 + static_cast<uint64_t>(i3 / r3) * src0->nb[3];
                        ka.src1_va = va1 + static_cast<uint64_t>(i3) * src1->nb[3];
                        ka.dst_va  = vad + static_cast<uint64_t>(i3) * op->nb[3];
                        ka.K       = K;
                        ka.N       = N;
                        ka.M       = M;
                        ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb11    = wmma_nb11;
                        ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                        ka.nb02    = 0u;
                        ka.nb12    = static_cast<uint32_t>(src1->nb[2]);
                        ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                        ka.ne2     = static_cast<uint32_t>(r2);
                        ka.nb03    = static_cast<uint32_t>(src0->nb[2]);
                        ka.nb13    = static_cast<uint32_t>(static_cast<uint64_t>(r2) * src1->nb[2]);
                        ka.nb3     = static_cast<uint32_t>(static_cast<uint64_t>(r2) * op->nb[2]);
                        int rc = launch_async_locked(state, tile_kidx, tile_wg, gx, gy, &ka, bufs, 3u, barrier, ne2);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                        continue;
                    }
                    if (can_3d) {
                        ggml_kiln::ka_mul_mat_tile64_t ka = {};
                        ka.src0_va = va0 + static_cast<uint64_t>(i3 / r3) * src0->nb[3];
                        ka.src1_va = va1 + static_cast<uint64_t>(i3) * src1->nb[3];
                        ka.dst_va  = vad + static_cast<uint64_t>(i3) * op->nb[3];
                        ka.K       = K;
                        ka.N       = N;
                        ka.M       = M;
                        ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb11    = wmma_nb11;
                        ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                        ka.nb02    = (src0->ne[2] == 1) ? 0u : static_cast<uint32_t>(src0->nb[2]);
                        ka.nb12    = static_cast<uint32_t>(src1->nb[2]);
                        ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                        int rc = launch_async_locked(state, tile_kidx, tile_wg, gx, gy, &ka, bufs, 3u, barrier, ne2);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                        continue;
                    }
                    for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                        ggml_kiln::ka_mul_mat_tile64_t ka = {};
                        ka.src0_va = va0 + static_cast<uint64_t>(i2 / r2) * src0->nb[2] +
                                           static_cast<uint64_t>(i3 / r3) * src0->nb[3];
                        ka.src1_va = va1 + static_cast<uint64_t>(i2) * src1->nb[2] +
                                           static_cast<uint64_t>(i3) * src1->nb[3];
                        ka.dst_va  = vad + static_cast<uint64_t>(i2) * op->nb[2] +
                                           static_cast<uint64_t>(i3) * op->nb[3];
                        ka.K       = K;
                        ka.N       = N;
                        ka.M       = M;
                        ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb11    = wmma_nb11;
                        ka.nb1     = static_cast<uint32_t>(op->nb[1]);

                        int rc = launch_async_locked(state, tile_kidx, tile_wg, gx, gy, &ka, bufs, 3u, barrier);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                    }
                }
                return GGML_STATUS_SUCCESS;
            }

            // Decode / small-M path: 4-wave Split-K vec4 (opt-in W32 via GGML_KILN_USE_W32=1).
            static const bool use_w32 = (std::getenv("GGML_KILN_USE_W32") != nullptr);
            int kidx = -1;
            uint32_t k_arg = K;
            uint32_t dec_nb11 = static_cast<uint32_t>(src1->nb[1]);
            uint32_t vec_wg = 128u;
            switch (src0->type) {
                case GGML_TYPE_F32:
                    if (K <= 32u && M >= 1u && M <= 8u && N >= 32u &&
                        (static_cast<uint64_t>(M) * src1->nb[1] + K * 4u) <= 0x7fffffffULL) {
                        kidx = state->kernels.mul_mat_small_k_f32;
                        vec_wg = 64u;
                    } else if (use_w32 || (N >= 256u && K <= 256u)) {
                        kidx = state->kernels.mul_mat_w32_f32;
                        vec_wg = 64u;
                    } else if (N <= 512u && K >= 512u && (K & 3u) == 0u) {
                        kidx = state->kernels.mul_mat_vec1_f32;
                        vec_wg = 128u;
                    } else {
                        kidx = state->kernels.mul_mat_vec4_f32;
                    }
                    break;
                case GGML_TYPE_F16:
                    if (N <= 256u) {
                        vec_wg = 32u;
                        kidx = state->kernels.mul_mat_w32_r1_f16;
                    } else if (N >= 16384u) {
                        vec_wg = 128u;
                        kidx = state->kernels.mul_mat_w32_f16_r16;
                    } else if (K < 512u) {
                        vec_wg = 32u;
                        kidx = state->kernels.mul_mat_w32_r4_f16;
                    } else {
                        vec_wg = 128u;
                        kidx = state->kernels.mul_mat_vec4_f16;
                    }
                    break;
                case GGML_TYPE_BF16:
                    if (N <= 128u && K >= 1024u) {
                        vec_wg = 256u;
                        kidx = state->kernels.mul_mat_vec1_bf16;
                    } else if (N <= 256u) {
                        vec_wg = 32u;
                        kidx = state->kernels.mul_mat_w32_r1_bf16;
                    } else if (N >= 16384u) {
                        vec_wg = 128u;
                        kidx = state->kernels.mul_mat_w32_bf16_r16;
                    } else if (K < 512u) {
                        vec_wg = 32u;
                        kidx = state->kernels.mul_mat_w32_r4_bf16;
                    } else {
                        vec_wg = 128u;
                        kidx = state->kernels.mul_mat_vec4_bf16;
                    }
                    break;
                case GGML_TYPE_Q8_0:
                    k_arg /= 32u;
                    if (M == 3u && N >= 64u) {
                        kidx = state->kernels.mul_mat_w32_q8_0_r2_m3;
                        vec_wg = 128u;
                    } else if (M >= 2u && M <= 5u && N >= 64u) {
                        kidx = state->kernels.mul_mat_w32_q8_0_r2_m5;
                        vec_wg = 128u;
                    } else if (M >= 2u && M <= 8u && N >= 64u) {
                        kidx = state->kernels.mul_mat_w32_q8_0_m8;
                        vec_wg = 128u;
                    } else if (N <= 256u) {
                        if (use_q4_dot4_enabled() && M == 1u && op->ne[2] == 1 && op->ne[3] == 1 && N >= 128u && (k_arg % 8u) == 0u && (!state->prefer_q8_pq || has_q8_1_cached_locked(state, va1, K, 1u))) {
                            uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                            if (ensure_q8_1_locked(state, va1, bo1, K, 1u, static_cast<uint32_t>(src1->nb[1]), q8_va, q8_bo, q8_st)) {
                                va1 = q8_va; bo1 = q8_bo; bufs[1] = q8_bo;
                                kidx = state->kernels.mul_mat_w32_q8_0_q8_r2_w1;
                                vec_wg = 32u;
                            } else {
                                kidx = state->kernels.mul_mat_vec1_q8_0;
                            }
                        } else {
                            kidx = state->kernels.mul_mat_vec1_q8_0;
                        }
                    } else if (k_arg == 8u && N >= 512u) {
                        kidx = state->kernels.mul_mat_w32_r8_q8_0;
                        vec_wg = 128u;
                    } else if (k_arg <= 16u) {
                        kidx = state->kernels.mul_mat_w32_q8_0;
                        vec_wg = 64u;
                    } else {
                        kidx = state->kernels.mul_mat_vec4_q8_0;
                    }
                    break;
                case GGML_TYPE_Q4_0:  kidx = state->kernels.mul_mat_vec4_q4_0;  k_arg /= 32u; break;
                case GGML_TYPE_MXFP4: kidx = state->kernels.mul_mat_vec4_mxfp4; k_arg /= 32u; break;
                case GGML_TYPE_Q4_K:
                    k_arg /= 256u;
                    if (N <= 256u) {
                        if (use_q4_dot4_enabled() && M == 1u && op->ne[2] == 1 && op->ne[3] == 1) {
                            uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                            if (ensure_q8_1_locked(state, va1, bo1, K, 1u, static_cast<uint32_t>(src1->nb[1]), q8_va, q8_bo, q8_st)) {
                                va1 = q8_va; bo1 = q8_bo; bufs[1] = q8_bo;
                                kidx = state->kernels.mul_mat_vec1_q4_K_q8;
                                vec_wg = 128u;
                            } else {
                                kidx = state->kernels.mul_mat_vec1_q4_K;
                                vec_wg = 128u;
                            }
                        } else {
                            kidx = state->kernels.mul_mat_vec1_q4_K;
                            vec_wg = 128u;
                        }
                    } else if (use_q4_dot4_enabled() && M == 1u && op->ne[2] == 1 && op->ne[3] == 1 && K == 512u && N >= 512u && (N % 16u) == 0u) {
                        kidx = state->kernels.mul_mat_w32_q4_K_k512_r4_lds;
                        vec_wg = 128u;
                    } else if (use_q4_dot4_enabled() && M == 1u && op->ne[2] == 1 && op->ne[3] == 1 && N >= 512u) {
                        uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                        if (ensure_q8_1_locked(state, va1, bo1, K, 1u, static_cast<uint32_t>(src1->nb[1]), q8_va, q8_bo, q8_st)) {
                            va1 = q8_va; bo1 = q8_bo; bufs[1] = q8_bo;
                            kidx = state->kernels.mul_mat_w32_q4_K_q8_r2;
                            vec_wg = 128u;
                        } else {
                            kidx = state->kernels.mul_mat_w32_q4_K_r2;
                            vec_wg = 128u;
                        }
                    } else if (k_arg <= 64u && N >= 512u) {
                        kidx = state->kernels.mul_mat_w32_q4_K_r2;
                        vec_wg = 128u;
                    } else {
                        kidx = state->kernels.mul_mat_vec4_q4_K;
                    }
                    break;
                case GGML_TYPE_PQ4_1:
                    k_arg /= 128u;
                    if (M == 1u && N >= 128u && N <= 256u && op->ne[2] == 1 && op->ne[3] == 1) {
                        uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                        if (!ensure_q8_pq_locked(state, va1, bo1, K, 1u, static_cast<uint32_t>(src1->nb[1]), q8_va, q8_bo, q8_st)) {
                            return GGML_STATUS_FAILED;
                        }
                        va1 = q8_va; bo1 = q8_bo; bufs[1] = q8_bo; dec_nb11 = q8_st;
                        kidx = state->kernels.mul_mat_w32_pq4_1_q8_r2_w1;
                        vec_wg = 32u;
                    } else if (N <= 256u && op->ne[2] == 1 && op->ne[3] == 1) {
                        uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                        if (!ensure_q8_pq_locked(state, va1, bo1, K, M, static_cast<uint32_t>(src1->nb[1]), q8_va, q8_bo, q8_st)) {
                            return GGML_STATUS_FAILED;
                        }
                        va1 = q8_va; bo1 = q8_bo; bufs[1] = q8_bo; dec_nb11 = q8_st;
                        kidx = state->kernels.mul_mat_vec1_pq4_1_q8;
                        vec_wg = 128u;
                    } else if (M == 1u && op->ne[2] == 1 && op->ne[3] == 1 && K == 512u && N >= 512u && (N % 32u) == 0u) {
                        kidx = state->kernels.mul_mat_w32_pq4_1_k512_r4_lds;
                        vec_wg = 128u;
                    } else {
                        uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                        if (!ensure_q8_pq_locked(state, va1, bo1, K, M * ne2_eff * static_cast<uint32_t>(op->ne[3]),
                                                 static_cast<uint32_t>(src1->nb[1]), q8_va, q8_bo, q8_st)) {
                            return GGML_STATUS_FAILED;
                        }
                        va1 = q8_va; bo1 = q8_bo; bufs[1] = q8_bo; dec_nb11 = q8_st;
                        kidx = state->kernels.mul_mat_w32_pq4_1_q8_r2;
                        vec_wg = 128u;
                    }
                    break;
                case GGML_TYPE_Q5_K:
                    k_arg /= 256u;
                    kidx = state->kernels.mul_mat_w32_q5_K;
                    vec_wg = 128u;
                    break;
                case GGML_TYPE_Q6_K: {
                    static const char * q6_r4_env = std::getenv("GGML_KILN_Q6_R4");
                    const bool use_q6_r4 = (!q6_r4_env || std::strcmp(q6_r4_env, "0") != 0);
                    k_arg /= 256u;
                    if (M == 3u && N >= 64u) {
                        kidx = (use_q6_r4 && N >= 2048u)
                            ? state->kernels.mul_mat_w32_q6_K_r4_m3
                            : state->kernels.mul_mat_w32_q6_K_r2_m3;
                        vec_wg = 128u;
                    } else if (M == 4u && use_q6_r4 && N >= 2048u) {
                        kidx = state->kernels.mul_mat_w32_q6_K_r4_m4;
                        vec_wg = 128u;
                    } else if (M >= 2u && M <= 5u && N >= 64u) {
                        kidx = state->kernels.mul_mat_w32_q6_K_r2_m5;
                        vec_wg = 128u;
                    } else if (M >= 2u && M <= 8u && N >= 64u) {
                        kidx = state->kernels.mul_mat_w32_q6_K_m8;
                        vec_wg = 128u;
                    } else if (k_arg <= 64u && N >= 512u) {
                        kidx = state->kernels.mul_mat_w32_q6_K_r2;
                        vec_wg = 128u;
                    } else {
                        kidx = state->kernels.mul_mat_vec4_q6_K;
                    }
                    break;
                }
                default: return GGML_STATUS_FAILED;
            }

            const bool is_small_k = (kidx == state->kernels.mul_mat_small_k_f32);
            const bool is_m8      = (kidx == state->kernels.mul_mat_w32_q6_K_m8 ||
                                     kidx == state->kernels.mul_mat_w32_q6_K_r2_m5 ||
                                     kidx == state->kernels.mul_mat_w32_q6_K_r2_m3 ||
                                     kidx == state->kernels.mul_mat_w32_q6_K_r4_m3 ||
                                     kidx == state->kernels.mul_mat_w32_q6_K_r4_m4 ||
                                     kidx == state->kernels.mul_mat_w32_q8_0_m8 ||
                                     kidx == state->kernels.mul_mat_w32_q8_0_r2_m5 ||
                                     kidx == state->kernels.mul_mat_w32_q8_0_r2_m3);
            const bool is_r1 = (kidx == state->kernels.mul_mat_vec1_q8_0 ||
                                kidx == state->kernels.mul_mat_vec1_q4_K ||
                                kidx == state->kernels.mul_mat_vec1_q4_K_q8 ||
                                kidx == state->kernels.mul_mat_vec1_pq4_1_q8 ||
                                kidx == state->kernels.mul_mat_vec1_f32 ||
                                kidx == state->kernels.mul_mat_vec1_bf16 ||
                                kidx == state->kernels.mul_mat_w32_r1_bf16 ||
                                kidx == state->kernels.mul_mat_w32_r1_f16);
            const bool is_r32 = (kidx == state->kernels.mul_mat_w32_r8_q8_0 ||
                                 kidx == state->kernels.mul_mat_w32_pq4_1_k512_r4_lds);
            const bool is_r16 = (kidx == state->kernels.mul_mat_w32_q4_K ||
                                 kidx == state->kernels.mul_mat_w32_q4_K_k512_r4_lds ||
                                 kidx == state->kernels.mul_mat_w32_q5_K ||
                                 kidx == state->kernels.mul_mat_w32_q6_K ||
                                 kidx == state->kernels.mul_mat_w32_q6_K_r4_m3 ||
                                 kidx == state->kernels.mul_mat_w32_q6_K_r4_m4 ||
                                 kidx == state->kernels.mul_mat_w32_bf16_r16 ||
                                 kidx == state->kernels.mul_mat_w32_f16_r16);
            const bool is_r8  = (kidx == state->kernels.mul_mat_w32_q6_K_r2 ||
                                 kidx == state->kernels.mul_mat_w32_q4_K_r2 ||
                                 kidx == state->kernels.mul_mat_w32_q4_K_q8_r2 ||
                                 kidx == state->kernels.mul_mat_w32_pq4_1_q8_r2 ||
                                 kidx == state->kernels.mul_mat_w32_q6_K_r2_m5 ||
                                 kidx == state->kernels.mul_mat_w32_q6_K_r2_m3 ||
                                 kidx == state->kernels.mul_mat_w32_q8_0_r2_m5 ||
                                 kidx == state->kernels.mul_mat_w32_q8_0_r2_m3);
            const bool is_r2_w1 = (kidx == state->kernels.mul_mat_w32_q4_K_q8_r2_w1 ||
                                   kidx == state->kernels.mul_mat_w32_q8_0_q8_r2_w1 ||
                                   kidx == state->kernels.mul_mat_w32_pq4_1_q8_r2_w1);
            const uint32_t gx = is_small_k ? div_ceil_u32(N, 64u) :
                                (is_r2_w1 ? div_ceil_u32(N, 2u) :
                                (is_r1 ? N : (is_r32 ? div_ceil_u32(N, 32u) :
                                (is_r16 ? div_ceil_u32(N, 16u) :
                                (is_r8 ? div_ceil_u32(N, 8u) : div_ceil_u32(N, 4u))))));
            const uint32_t gy = (is_small_k || is_m8) ? 1u : M;
            const uint32_t ne2 = ne2_eff;
            const bool can_3d = fits_u32_size(src0->nb[2]) &&
                                fits_u32_size(src1->nb[2]) &&
                                fits_u32_size(op->nb[2]) &&
                                fits_u32(r2) && r2 >= 1;
            int barrier = 4;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                if (can_3d) {
                    ggml_kiln::ka_mul_mat_vec4_t ka = {};
                    ka.src0_va = va0 + static_cast<uint64_t>(i3 / r3) * src0->nb[3];
                    ka.src1_va = va1 + static_cast<uint64_t>(i3) * src1->nb[3];
                    ka.dst_va  = vad + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.K       = k_arg;
                    ka.N       = N;
                    ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb11    = dec_nb11;
                    ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                    ka.pad     = (is_small_k || is_m8) ? M : 0u;
                    ka.nb02    = static_cast<uint32_t>(src0->nb[2]);
                    ka.nb12    = static_cast<uint32_t>(src1->nb[2]);
                    ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                    ka.r2      = static_cast<uint32_t>(r2);

                    int rc = launch_async_locked(state, kidx, vec_wg, gx, gy, &ka, bufs, 3u, barrier, ne2);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                } else {
                    for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                        ggml_kiln::ka_mul_mat_vec4_t ka = {};
                        ka.src0_va = va0 + static_cast<uint64_t>(i2 / r2) * src0->nb[2] +
                                           static_cast<uint64_t>(i3 / r3) * src0->nb[3];
                        ka.src1_va = va1 + static_cast<uint64_t>(i2) * src1->nb[2] +
                                           static_cast<uint64_t>(i3) * src1->nb[3];
                        ka.dst_va  = vad + static_cast<uint64_t>(i2) * op->nb[2] +
                                           static_cast<uint64_t>(i3) * op->nb[3];
                        ka.K       = k_arg;
                        ka.N       = N;
                        ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb11    = dec_nb11;
                        ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                        ka.pad     = (is_small_k || is_m8) ? M : 0u;
                        ka.r2      = 1u;

                        int rc = launch_async_locked(state, kidx, vec_wg, gx, gy, &ka, bufs, 3u, barrier);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                    }
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_MUL_MAT_ID: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const struct ggml_tensor * ids  = op->src[2];
            uint64_t va0 = 0, va1 = 0, vai = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bo1 = nullptr, * boi = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) ||
                !resolve_tensor_va(src1, va1, bo1) ||
                !resolve_tensor_va(ids,  vai, boi) ||
                !resolve_tensor_va(op,   vad, bod)) {
                return GGML_STATUS_FAILED;
            }

            static const bool use_w32 = (std::getenv("GGML_KILN_USE_W32") != nullptr);
            int kidx = -1;
            uint32_t k_arg = static_cast<uint32_t>(src0->ne[0]);
            uint32_t id_wg = 128u;
            switch (src0->type) {
                case GGML_TYPE_F32:  kidx = state->kernels.mul_mat_id_vec4_f32;  break;
                case GGML_TYPE_F16:
                    kidx = state->kernels.mul_mat_id_w32_r4_f16;
                    id_wg = 32u;
                    break;
                case GGML_TYPE_BF16:
                    kidx = state->kernels.mul_mat_id_w32_r4_bf16;
                    id_wg = 32u;
                    break;
                case GGML_TYPE_Q8_0:
                    k_arg /= 32u;
                    if (use_w32) { kidx = state->kernels.mul_mat_id_w32_q8_0; id_wg = 64u; }
                    else { kidx = state->kernels.mul_mat_id_vec4_q8_0; }
                    break;
                case GGML_TYPE_Q4_0:  kidx = state->kernels.mul_mat_id_vec4_q4_0;  k_arg /= 32u; break;
                case GGML_TYPE_MXFP4:
                    kidx = state->kernels.mul_mat_id_w32_mxfp4;
                    id_wg = 128u;
                    k_arg /= 32u;
                    break;
                case GGML_TYPE_Q4_K:
                    kidx = state->kernels.mul_mat_id_w32_q4_K;
                    id_wg = 128u;
                    k_arg /= 256u;
                    break;
                case GGML_TYPE_PQ4_1:
                    kidx = state->kernels.mul_mat_id_w32_pq4_1_q8_r2;
                    id_wg = 128u;
                    k_arg /= 128u;
                    break;
                case GGML_TYPE_Q6_K: kidx = state->kernels.mul_mat_id_vec4_q6_K; k_arg /= 256u; break;
                default: return GGML_STATUS_FAILED;
            }

            const uint32_t N      = static_cast<uint32_t>(op->ne[0]);
            const uint32_t n_used = static_cast<uint32_t>(op->ne[1]);
            const uint32_t n_tok  = static_cast<uint32_t>(op->ne[2]);
            if (N == 0 || n_used == 0 || n_tok == 0) {
                return GGML_STATUS_SUCCESS;
            }

            ggml_kiln::ka_mul_mat_id_t ka = {};
            ka.src0_va  = va0;
            ka.src1_va  = va1;
            ka.ids_va   = vai;
            ka.dst_va   = vad;
            ka.K        = k_arg;
            ka.N        = N;
            ka.n_expert = static_cast<uint32_t>(src0->ne[2]);
            ka.n_x      = static_cast<uint32_t>(src1->ne[1]);
            ka.nb01     = static_cast<uint32_t>(src0->nb[1]);
            ka.nb02     = static_cast<uint32_t>(src0->nb[2]);
            ka.nb11     = static_cast<uint32_t>(src1->nb[1]);
            ka.nb12     = static_cast<uint32_t>(src1->nb[2]);
            ka.ids_nb0  = static_cast<uint32_t>(ids->nb[0]);
            ka.ids_nb1  = static_cast<uint32_t>(ids->nb[1]);
            ka.dst_nb1  = static_cast<uint32_t>(op->nb[1]);
            ka.dst_nb2  = static_cast<uint32_t>(op->nb[2]);

            kiln_gpu_buffer * bufs[5] = { bo0, bo1, boi, bod, nullptr };
            // Prefer GFX11 WMMA 64x16x16 MoE GEMM for BF16/F16 prefill (K % 16 == 0, n_tok >= 8)
            static const bool disable_wmma_id = (std::getenv("GGML_KILN_DISABLE_WMMA") != nullptr);
            int wmma_id_kidx = -1;
            uint32_t wmma_batch = 16u;
            if (!disable_wmma_id &&
                (n_tok >= 8u || (src0->type == GGML_TYPE_MXFP4 && n_tok >= 4u)) &&
                ka.n_expert <= 1024u && n_used <= 256u) {
                if (src0->type == GGML_TYPE_BF16 && (ka.K % 16u) == 0u) {
                    wmma_id_kidx = state->kernels.mul_mat_id_wmma_bf16;
                    wmma_batch   = 32u;
                } else if (src0->type == GGML_TYPE_F16 && (ka.K % 16u) == 0u) {
                    wmma_id_kidx = state->kernels.mul_mat_id_wmma_f16;
                    wmma_batch   = 32u;
                } else if (src0->type == GGML_TYPE_Q8_0 && (src0->ne[0] % 32) == 0) {
                    wmma_id_kidx = state->kernels.mul_mat_id_wmma_q8_0_t32;
                    wmma_batch   = 32u;
                } else if (src0->type == GGML_TYPE_MXFP4 && (src0->ne[0] % 32) == 0) {
                    wmma_id_kidx = state->kernels.mul_mat_id_wmma_mxfp4_t32;
                    wmma_batch   = 32u;
                } else if (src0->type == GGML_TYPE_Q4_K && (src0->ne[0] % 256) == 0) {
                    wmma_id_kidx = state->kernels.mul_mat_id_wmma_q4_K_t32;
                    wmma_batch   = 32u;
                } else if (src0->type == GGML_TYPE_PQ4_1 && (src0->ne[0] % 128) == 0) {
                    wmma_id_kidx = state->kernels.mul_mat_id_wmma_pq4_1_t32;
                    wmma_batch   = 32u;
                }
            }
            if (wmma_id_kidx >= 0) {
                uint64_t tva = 0;
                kiln_gpu_buffer * tbo = nullptr;
                uint32_t max_tasks = 0;
                if (ensure_moe_plan_locked(state, vai, boi, ka.ids_nb0, ka.ids_nb1,
                                           n_used, n_tok, ka.n_expert, tva, tbo, max_tasks, wmma_batch)) {
                    ka.ids_va = tva;
                    if (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_MXFP4 ||
                        src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_PQ4_1) {
                        ka.K = static_cast<uint32_t>(src0->ne[0]);
                    }
                    if (src0->type == GGML_TYPE_PQ4_1) {
                        uint64_t fw_va = 0; kiln_gpu_buffer * fw_bo = nullptr; uint32_t fw_st = 0;
                        const uint32_t total_x_rows = ka.n_x * n_tok;
                        if (!ensure_fwht_f32_locked(state, va1, bo1, ka.K, total_x_rows, ka.nb11, fw_va, fw_bo, fw_st)) {
                            return GGML_STATUS_FAILED;
                        }
                        ka.src1_va = fw_va; bufs[1] = fw_bo; ka.nb11 = fw_st; ka.nb12 = fw_st * ka.n_x;
                    }
                    bufs[4] = tbo;
                    int rc = launch_async_locked(state, wmma_id_kidx,
                                                 128u, div_ceil_u32(N, 64u), 1u,
                                                 &ka, bufs, 5u, 2, max_tasks);
                    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                }
            }
            int t8_kidx = -1;
            if (src0->type == GGML_TYPE_Q8_0) t8_kidx = state->kernels.mul_mat_id_t8_q8_0;
            else if (src0->type == GGML_TYPE_BF16 && (ka.K & 3u) == 0u) t8_kidx = state->kernels.mul_mat_id_t8_bf16;
            else if (src0->type == GGML_TYPE_F16  && (ka.K & 3u) == 0u) t8_kidx = state->kernels.mul_mat_id_t8_f16;
            if (t8_kidx >= 0 && n_tok >= 8u && ka.n_expert <= 1024u && n_used <= 256u) {
                uint64_t tva = 0;
                kiln_gpu_buffer * tbo = nullptr;
                uint32_t max_tasks = 0;
                if (ensure_moe_plan_locked(state, vai, boi, ka.ids_nb0, ka.ids_nb1,
                                           n_used, n_tok, ka.n_expert, tva, tbo, max_tasks, 8u)) {
                    ka.ids_va = tva;
                    bufs[4] = tbo;
                    int rc = launch_async_locked(state, t8_kidx,
                                                 128u, div_ceil_u32(N, 8u), 1u,
                                                 &ka, bufs, 5u, 2, max_tasks);
                    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                }
            }
            if (kidx == state->kernels.mul_mat_id_w32_pq4_1_q8_r2) {
                uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                const uint32_t total_x_rows = ka.n_x * n_tok;
                if (!ensure_q8_pq_locked(state, va1, bo1, static_cast<uint32_t>(src0->ne[0]), total_x_rows, ka.nb11, q8_va, q8_bo, q8_st)) {
                    return GGML_STATUS_FAILED;
                }
                ka.src1_va = q8_va; bufs[1] = q8_bo; ka.nb11 = q8_st; ka.nb12 = q8_st * ka.n_x;
            }
            const uint32_t id_gx = (kidx == state->kernels.mul_mat_id_w32_q4_K ||
                                    kidx == state->kernels.mul_mat_id_w32_mxfp4)
                                       ? div_ceil_u32(N, 16u)
                                   : (kidx == state->kernels.mul_mat_id_w32_q4_K_r2 ||
                                      kidx == state->kernels.mul_mat_id_w32_pq4_1_q8_r2)
                                       ? div_ceil_u32(N, 8u)
                                       : div_ceil_u32(N, 4u);
            int rc = launch_async_locked(state, kidx, id_wg, id_gx, n_used,
                                         &ka, bufs, 4u, 4, n_tok);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            uint64_t va0 = 0, va1 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bo1 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) ||
                !resolve_tensor_va(src1, va1, bo1) ||
                !resolve_tensor_va(op,   vad, bod)) {
                return GGML_STATUS_FAILED;
            }

            uint32_t op_code = 0;
            if (op->op == GGML_OP_SUB) op_code = 1;
            else if (op->op == GGML_OP_MUL) op_code = 2;
            else if (op->op == GGML_OP_DIV) op_code = 3;
            if (src1->type == GGML_TYPE_F16) op_code |= 4u;

            const uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            if (ne0 == 0 || ne1 == 0) {
                return GGML_STATUS_SUCCESS;
            }
            const uint32_t nb10 = (src1->ne[0] == 1) ? 0u : static_cast<uint32_t>(src1->nb[0]);
            const uint32_t nb11 = (src1->ne[1] == 1) ? 0u : static_cast<uint32_t>(src1->nb[1]);
            const bool use_vec4 = (op_code <= 3u) && ((ne0 & 3u) == 0u) &&
                                  src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                                  (nb10 == sizeof(float) || nb10 == 0u);
            const int bin_k = use_vec4 ? state->kernels.bin_2d_vec4_f32 : state->kernels.bin_2d_f32;
            const uint32_t bin_gx = use_vec4 ? div_ceil_u32(ne0, 256u) : div_ceil_u32(ne0, 64u);
            kiln_gpu_buffer * bufs[3] = { bo0, bo1, bod };

            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            const uint32_t ne3 = static_cast<uint32_t>(op->ne[3]);
            const bool can_3d = (ne2 > 0u) && (src1->ne[2] == 1 || src1->ne[2] == op->ne[2]) &&
                                fits_u32_size(src0->nb[2]) && fits_u32_size(src1->nb[2]) && fits_u32_size(op->nb[2]);
            const bool can_4d = can_3d && ne3 > 1u &&
                                (static_cast<uint64_t>(ne2) * ne3 <= 65535u) &&
                                (src1->ne[3] == 1 || src1->ne[3] == op->ne[3]) &&
                                fits_u32_size(src0->nb[3]) && fits_u32_size(src1->nb[3]) && fits_u32_size(op->nb[3]);
            if (can_4d) {
                ggml_kiln::ka_bin_2d_t ka = {};
                ka.src0_va = va0;
                ka.src1_va = va1;
                ka.dst_va  = vad;
                ka.ne0     = ne0;
                ka.nb00    = static_cast<uint32_t>(src0->nb[0]);
                ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                ka.nb10    = nb10;
                ka.nb11    = nb11;
                ka.nb0     = static_cast<uint32_t>(op->nb[0]);
                ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                ka.op_code = op_code;
                ka.nb02    = static_cast<uint32_t>(src0->nb[2]);
                ka.nb12    = (src1->ne[2] == 1) ? 0u : static_cast<uint32_t>(src1->nb[2]);
                ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                ka.ne2     = ne2;
                ka.nb03    = static_cast<uint32_t>(src0->nb[3]);
                ka.nb13    = (src1->ne[3] == 1) ? 0u : static_cast<uint32_t>(src1->nb[3]);
                ka.nb3     = static_cast<uint32_t>(op->nb[3]);
                int rc = launch_async_locked(state, bin_k,
                                             64u, bin_gx, ne1,
                                             &ka, bufs, 3u, 1, ne2 * ne3);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                const int64_t s1_i3 = i3 % src1->ne[3];
                if (can_3d) {
                    ggml_kiln::ka_bin_2d_t ka = {};
                    ka.src0_va = va0 + static_cast<uint64_t>(i3)    * src0->nb[3];
                    ka.src1_va = va1 + static_cast<uint64_t>(s1_i3) * src1->nb[3];
                    ka.dst_va  = vad + static_cast<uint64_t>(i3)    * op->nb[3];
                    ka.ne0     = ne0;
                    ka.nb00    = static_cast<uint32_t>(src0->nb[0]);
                    ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb10    = nb10;
                    ka.nb11    = nb11;
                    ka.nb0     = static_cast<uint32_t>(op->nb[0]);
                    ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                    ka.op_code = op_code;
                    ka.nb02    = static_cast<uint32_t>(src0->nb[2]);
                    ka.nb12    = (src1->ne[2] == 1) ? 0u : static_cast<uint32_t>(src1->nb[2]);
                    ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                    int rc = launch_async_locked(state, bin_k,
                                                 64u, bin_gx, ne1,
                                                 &ka, bufs, 3u, barrier, ne2);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                } else {
                    for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                        const int64_t s1_i2 = i2 % src1->ne[2];
                        ggml_kiln::ka_bin_2d_t ka = {};
                        ka.src0_va = va0 + static_cast<uint64_t>(i2)    * src0->nb[2] +
                                           static_cast<uint64_t>(i3)    * src0->nb[3];
                        ka.src1_va = va1 + static_cast<uint64_t>(s1_i2) * src1->nb[2] +
                                           static_cast<uint64_t>(s1_i3) * src1->nb[3];
                        ka.dst_va  = vad + static_cast<uint64_t>(i2)    * op->nb[2] +
                                           static_cast<uint64_t>(i3)    * op->nb[3];
                        ka.ne0     = ne0;
                        ka.nb00    = static_cast<uint32_t>(src0->nb[0]);
                        ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb10    = nb10;
                        ka.nb11    = nb11;
                        ka.nb0     = static_cast<uint32_t>(op->nb[0]);
                        ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                        ka.op_code = op_code;

                        int rc = launch_async_locked(state, bin_k,
                                                     64u, bin_gx, ne1,
                                                     &ka, bufs, 3u, barrier);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                    }
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_SCALE: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const float scale = ggml_get_op_params_f32(op, 0);
            const float bias  = ggml_get_op_params_f32(op, 1);
            kiln_gpu_buffer * bufs[2] = { bo0, bod };
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
                const uint32_t n = static_cast<uint32_t>(ggml_nelements(op));
                if (n == 0) return GGML_STATUS_SUCCESS;

                ggml_kiln::ka_scale_t ka = {};
                ka.src_va = va0;
                ka.dst_va = vad;
                ka.n      = n;
                ka.scale  = scale;
                ka.bias   = bias;
                int rc = launch_async_locked(state, state->kernels.scale_f32,
                                             64u, div_ceil_u32(n, 64u), 1u,
                                             &ka, bufs, 2u, 1);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            const uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            const uint32_t ne3 = static_cast<uint32_t>(op->ne[3]);
            if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) return GGML_STATUS_SUCCESS;
            const bool can_3d = fits_u32_size(src0->nb[2]) && fits_u32_size(op->nb[2]);
            if (can_3d && ne3 > 1u && (static_cast<uint64_t>(ne2) * ne3 <= 65535u) &&
                src0->nb[3] == static_cast<size_t>(ne2) * src0->nb[2] &&
                op->nb[3]   == static_cast<size_t>(ne2) * op->nb[2]) {
                ggml_kiln::ka_scale_strided_t ka = {};
                ka.src_va = va0;
                ka.dst_va = vad;
                ka.ne0    = ne0;
                ka.nb00   = static_cast<uint32_t>(src0->nb[0]);
                ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                ka.nb0    = static_cast<uint32_t>(op->nb[0]);
                ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                ka.nb2    = static_cast<uint32_t>(op->nb[2]);
                ka.scale  = scale;
                ka.bias   = bias;
                int rc = launch_async_locked(state, state->kernels.scale_strided_f32,
                                             64u, div_ceil_u32(ne0, 64u), ne1,
                                             &ka, bufs, 2u, 1, ne2 * ne3);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                if (can_3d) {
                    ggml_kiln::ka_scale_strided_t ka = {};
                    ka.src_va = va0 + static_cast<uint64_t>(i3) * src0->nb[3];
                    ka.dst_va = vad + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0    = ne0;
                    ka.nb00   = static_cast<uint32_t>(src0->nb[0]);
                    ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb0    = static_cast<uint32_t>(op->nb[0]);
                    ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                    ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                    ka.nb2    = static_cast<uint32_t>(op->nb[2]);
                    ka.scale  = scale;
                    ka.bias   = bias;
                    int rc = launch_async_locked(state, state->kernels.scale_strided_f32,
                                                 64u, div_ceil_u32(ne0, 64u), ne1,
                                                 &ka, bufs, 2u, barrier, ne2);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                } else {
                    for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                        ggml_kiln::ka_scale_strided_t ka = {};
                        ka.src_va = va0 + static_cast<uint64_t>(i2) * src0->nb[2] + static_cast<uint64_t>(i3) * src0->nb[3];
                        ka.dst_va = vad + static_cast<uint64_t>(i2) * op->nb[2]   + static_cast<uint64_t>(i3) * op->nb[3];
                        ka.ne0    = ne0;
                        ka.nb00   = static_cast<uint32_t>(src0->nb[0]);
                        ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb0    = static_cast<uint32_t>(op->nb[0]);
                        ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                        ka.scale  = scale;
                        ka.bias   = bias;
                        int rc = launch_async_locked(state, state->kernels.scale_strided_f32,
                                                     64u, div_ceil_u32(ne0, 64u), ne1,
                                                     &ka, bufs, 2u, barrier, 1u);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                    }
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_UNARY: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            int op_code = -1;
            if (op->op == GGML_OP_SQR) {
                op_code = 3;
            } else if (op->op == GGML_OP_SQRT) {
                op_code = 4;
            } else if (op->op == GGML_OP_LOG) {
                op_code = 16;
            } else {
                op_code = map_unary_op(ggml_get_unary_op(op));
            }
            if (op_code < 0) return GGML_STATUS_FAILED;
            kiln_gpu_buffer * bufs[2] = { bo0, bod };
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
                const uint32_t n = static_cast<uint32_t>(ggml_nelements(op));
                if (n == 0) return GGML_STATUS_SUCCESS;
                ggml_kiln::ka_unary_t ka = {};
                ka.src_va  = va0;
                ka.dst_va  = vad;
                ka.ne0     = n;
                ka.op_code = static_cast<uint32_t>(op_code);
                ka.nb00    = sizeof(float);
                ka.nb01    = 0u;
                ka.nb0     = sizeof(float);
                ka.nb1     = 0u;
                int rc = launch_async_locked(state, state->kernels.unary_f32,
                                             64u, div_ceil_u32(n, 64u), 1u,
                                             &ka, bufs, 2u, 1);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            const uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            const uint32_t ne3 = static_cast<uint32_t>(op->ne[3]);
            if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) return GGML_STATUS_SUCCESS;
            const bool can_3d = fits_u32_size(src0->nb[2]) && fits_u32_size(op->nb[2]);
            if (can_3d && ne3 > 1u && (static_cast<uint64_t>(ne2) * ne3 <= 65535u) &&
                src0->nb[3] == static_cast<size_t>(ne2) * src0->nb[2] &&
                op->nb[3]   == static_cast<size_t>(ne2) * op->nb[2]) {
                ggml_kiln::ka_unary_t ka = {};
                ka.src_va  = va0;
                ka.dst_va  = vad;
                ka.ne0     = ne0;
                ka.op_code = static_cast<uint32_t>(op_code);
                ka.nb00    = static_cast<uint32_t>(src0->nb[0]);
                ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                ka.nb0     = static_cast<uint32_t>(op->nb[0]);
                ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                ka.nb02    = static_cast<uint32_t>(src0->nb[2]);
                ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                int rc = launch_async_locked(state, state->kernels.unary_f32,
                                             64u, div_ceil_u32(ne0, 64u), ne1,
                                             &ka, bufs, 2u, 1, ne2 * ne3);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                if (can_3d) {
                    ggml_kiln::ka_unary_t ka = {};
                    ka.src_va  = va0 + static_cast<uint64_t>(i3) * src0->nb[3];
                    ka.dst_va  = vad + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0     = ne0;
                    ka.op_code = static_cast<uint32_t>(op_code);
                    ka.nb00    = static_cast<uint32_t>(src0->nb[0]);
                    ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb0     = static_cast<uint32_t>(op->nb[0]);
                    ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                    ka.nb02    = static_cast<uint32_t>(src0->nb[2]);
                    ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                    int rc = launch_async_locked(state, state->kernels.unary_f32,
                                                 64u, div_ceil_u32(ne0, 64u), ne1,
                                                 &ka, bufs, 2u, barrier, ne2);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                } else {
                    for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                        ggml_kiln::ka_unary_t ka = {};
                        ka.src_va  = va0 + static_cast<uint64_t>(i2) * src0->nb[2] + static_cast<uint64_t>(i3) * src0->nb[3];
                        ka.dst_va  = vad + static_cast<uint64_t>(i2) * op->nb[2]   + static_cast<uint64_t>(i3) * op->nb[3];
                        ka.ne0     = ne0;
                        ka.op_code = static_cast<uint32_t>(op_code);
                        ka.nb00    = static_cast<uint32_t>(src0->nb[0]);
                        ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb0     = static_cast<uint32_t>(op->nb[0]);
                        ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                        int rc = launch_async_locked(state, state->kernels.unary_f32,
                                                     64u, div_ceil_u32(ne0, 64u), ne1,
                                                     &ka, bufs, 2u, barrier);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                    }
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_GLU: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            uint64_t va0 = 0, va1 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bo1 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            if (src1 && !resolve_tensor_va(src1, va1, bo1)) {
                return GGML_STATUS_FAILED;
            }
            const int op_code = map_glu_op(ggml_get_glu_op(op));
            if (op_code < 0) return GGML_STATUS_FAILED;
            const bool swapped = (ggml_get_op_params_i32(op, 1) != 0);

            const uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            const uint32_t ne3 = static_cast<uint32_t>(op->ne[3]);
            if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) return GGML_STATUS_SUCCESS;

            kiln_gpu_buffer * bufs[3] = { bo0, src1 ? bo1 : bo0, bod };
            const bool can_3d = fits_u32_size(src0->nb[2]) &&
                                (!src1 || fits_u32_size(src1->nb[2])) &&
                                fits_u32_size(op->nb[2]);
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                if (can_3d) {
                    ggml_kiln::ka_glu_t ka = {};
                    const uint64_t s0_slice = va0 + static_cast<uint64_t>(i3) * src0->nb[3];
                    if (src1) {
                        ka.gate_va  = s0_slice;
                        ka.up_va    = va1 + static_cast<uint64_t>(i3) * src1->nb[3];
                        ka.nb_gate  = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb_up    = static_cast<uint32_t>(src1->nb[1]);
                        ka.nb_gate2 = static_cast<uint32_t>(src0->nb[2]);
                        ka.nb_up2   = static_cast<uint32_t>(src1->nb[2]);
                    } else {
                        const uint64_t half_bytes = static_cast<uint64_t>(ne0) * sizeof(float);
                        ka.gate_va  = s0_slice + (swapped ? half_bytes : 0u);
                        ka.up_va    = s0_slice + (swapped ? 0u : half_bytes);
                        ka.nb_gate  = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb_up    = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb_gate2 = static_cast<uint32_t>(src0->nb[2]);
                        ka.nb_up2   = static_cast<uint32_t>(src0->nb[2]);
                    }
                    ka.dst_va  = vad + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0     = ne0;
                    ka.nb_dst  = static_cast<uint32_t>(op->nb[1]);
                    ka.op_code = static_cast<uint32_t>(op_code);
                    ka.nb_dst2 = static_cast<uint32_t>(op->nb[2]);
                    int rc = launch_async_locked(state, state->kernels.glu_2d_f32,
                                                 64u, div_ceil_u32(ne0, 64u), ne1,
                                                 &ka, bufs, 3u, barrier, ne2);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                    continue;
                }
                for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                    ggml_kiln::ka_glu_t ka = {};
                    const uint64_t s0_slice = va0 + static_cast<uint64_t>(i2) * src0->nb[2] +
                                                    static_cast<uint64_t>(i3) * src0->nb[3];
                    if (src1) {
                        const uint64_t s1_slice = va1 + static_cast<uint64_t>(i2) * src1->nb[2] +
                                                        static_cast<uint64_t>(i3) * src1->nb[3];
                        ka.gate_va = s0_slice;
                        ka.up_va   = s1_slice;
                        ka.nb_gate = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb_up   = static_cast<uint32_t>(src1->nb[1]);
                    } else {
                        const uint64_t half_bytes = static_cast<uint64_t>(ne0) * sizeof(float);
                        ka.gate_va = s0_slice + (swapped ? half_bytes : 0u);
                        ka.up_va   = s0_slice + (swapped ? 0u : half_bytes);
                        ka.nb_gate = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb_up   = static_cast<uint32_t>(src0->nb[1]);
                    }
                    ka.dst_va  = vad + static_cast<uint64_t>(i2) * op->nb[2] +
                                       static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0     = ne0;
                    ka.nb_dst  = static_cast<uint32_t>(op->nb[1]);
                    ka.op_code = static_cast<uint32_t>(op_code);

                    int rc = launch_async_locked(state, state->kernels.glu_2d_f32,
                                                 64u, div_ceil_u32(ne0, 64u), ne1,
                                                 &ka, bufs, 3u, barrier);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const int kidx = (op->op == GGML_OP_NORM) ? state->kernels.layer_norm_f32 : state->kernels.rms_norm_f32;
            const uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            const float eps = ggml_get_op_params_f32(op, 0);
            kiln_gpu_buffer * bufs[2] = { bo0, bod };

            if (ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
                const int64_t nrows = ggml_nrows(op);
                if (nrows <= 0 || ne0 == 0) return GGML_STATUS_SUCCESS;
                if (fits_u32(nrows)) {
                    ggml_kiln::ka_rms_norm_t ka = {};
                    ka.src_va = va0;
                    ka.dst_va = vad;
                    ka.ne0    = ne0;
                    ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                    ka.eps    = eps;
                    int rc = launch_async_locked(state, kidx,
                                                 64u, static_cast<uint32_t>(nrows), 1u,
                                                 &ka, bufs, 2u, 4);
                    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                }
            }

            const uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            const uint32_t ne3 = static_cast<uint32_t>(op->ne[3]);
            if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) return GGML_STATUS_SUCCESS;
            const bool can_3d = fits_u32_size(src0->nb[2]) && fits_u32_size(op->nb[2]);
            const bool can_4d = can_3d && fits_g12_yz(op->ne[3], state->is_gfx12) &&
                                fits_u32_size(src0->nb[3]) && fits_u32_size(op->nb[3]);
            if (can_4d) {
                ggml_kiln::ka_rms_norm_t ka = {};
                ka.src_va = va0;
                ka.dst_va = vad;
                ka.ne0    = ne0;
                ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                ka.eps    = eps;
                ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                ka.nb2    = static_cast<uint32_t>(op->nb[2]);
                ka.nb03   = static_cast<uint32_t>(src0->nb[3]);
                ka.nb3    = static_cast<uint32_t>(op->nb[3]);
                int rc = launch_async_locked(state, kidx,
                                             64u, ne1, ne2, &ka, bufs, 2u, 4, ne3);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            int barrier = 4;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                if (can_3d) {
                    ggml_kiln::ka_rms_norm_t ka = {};
                    ka.src_va = va0 + static_cast<uint64_t>(i3) * src0->nb[3];
                    ka.dst_va = vad + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0    = ne0;
                    ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                    ka.eps    = eps;
                    ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                    ka.nb2    = static_cast<uint32_t>(op->nb[2]);
                    int rc = launch_async_locked(state, kidx,
                                                 64u, ne1, ne2, &ka, bufs, 2u, barrier);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                } else {
                    for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                        ggml_kiln::ka_rms_norm_t ka = {};
                        ka.src_va = va0 + static_cast<uint64_t>(i2) * src0->nb[2] +
                                          static_cast<uint64_t>(i3) * src0->nb[3];
                        ka.dst_va = vad + static_cast<uint64_t>(i2) * op->nb[2] +
                                          static_cast<uint64_t>(i3) * op->nb[3];
                        ka.ne0    = ne0;
                        ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                        ka.eps    = eps;
                        int rc = launch_async_locked(state, kidx,
                                                     64u, ne1, 1u, &ka, bufs, 2u, barrier);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                    }
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_SOFT_MAX: {
            const struct ggml_tensor * src0  = op->src[0];
            const struct ggml_tensor * mask  = op->src[1];
            const struct ggml_tensor * sinks = op->src[2];
            uint64_t va0 = 0, vam = 0, vask = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bom = nullptr, * bosk = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            uint32_t mask_type = 0;
            if (mask) {
                if (!resolve_tensor_va(mask, vam, bom)) {
                    return GGML_STATUS_FAILED;
                }
                mask_type = (mask->type == GGML_TYPE_F32) ? 1u : 2u;
            }
            if (sinks) {
                if (!resolve_tensor_va(sinks, vask, bosk)) {
                    return GGML_STATUS_FAILED;
                }
            }

            const float scale = ggml_get_op_params_f32(op, 0);
            const uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            if (ne0 == 0 || ne1 == 0) return GGML_STATUS_SUCCESS;

            const uint32_t nb_mask1 = (!mask || mask->ne[1] == 1) ? 0u : static_cast<uint32_t>(mask->nb[1]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            const bool mask_3d_ok = (!mask || mask->ne[2] == 1 || mask->ne[2] == op->ne[2]);
            const bool can_3d = mask_3d_ok && fits_u32_size(src0->nb[2]) && fits_u32_size(op->nb[2]) &&
                                (!mask || mask->ne[2] == 1 || fits_u32_size(mask->nb[2]));
            const uint32_t nb_mask2 = (!mask || mask->ne[2] == 1) ? 0u : static_cast<uint32_t>(mask->nb[2]);
            kiln_gpu_buffer * bufs[4] = { bo0, bom, bosk, bod };
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                if (can_3d) {
                    ggml_kiln::ka_soft_max_t ka = {};
                    ka.src_va    = va0 + static_cast<uint64_t>(i3) * src0->nb[3];
                    ka.mask_va   = mask ? (vam + static_cast<uint64_t>(i3 % mask->ne[3]) * mask->nb[3]) : 0u;
                    ka.dst_va    = vad + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0       = ne0;
                    ka.nb01      = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb_mask1  = nb_mask1;
                    ka.nb1       = static_cast<uint32_t>(op->nb[1]);
                    ka.scale     = scale;
                    ka.mask_type = mask_type;
                    ka.nb02      = static_cast<uint32_t>(src0->nb[2]);
                    ka.nb_mask2  = nb_mask2;
                    ka.nb2       = static_cast<uint32_t>(op->nb[2]);
                    ka.sinks_va  = vask;

                    int rc = launch_async_locked(state, state->kernels.soft_max_f32,
                                                 64u, ne1, ne2,
                                                 &ka, bufs, 4u, barrier);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                } else {
                    for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                        ggml_kiln::ka_soft_max_t ka = {};
                        ka.src_va    = va0 + static_cast<uint64_t>(i2) * src0->nb[2] +
                                             static_cast<uint64_t>(i3) * src0->nb[3];
                        ka.mask_va   = mask ? (vam + static_cast<uint64_t>(i2 % mask->ne[2]) * mask->nb[2] +
                                                     static_cast<uint64_t>(i3 % mask->ne[3]) * mask->nb[3])
                                            : 0u;
                        ka.dst_va    = vad + static_cast<uint64_t>(i2) * op->nb[2] +
                                             static_cast<uint64_t>(i3) * op->nb[3];
                        ka.ne0       = ne0;
                        ka.nb01      = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb_mask1  = nb_mask1;
                        ka.nb1       = static_cast<uint32_t>(op->nb[1]);
                        ka.scale     = scale;
                        ka.mask_type = mask_type;
                        ka.sinks_va  = sinks ? (vask + static_cast<uint64_t>(i2) * sizeof(float)) : 0u;

                        int rc = launch_async_locked(state, state->kernels.soft_max_f32,
                                                     64u, ne1, 1u,
                                                     &ka, bufs, 4u, barrier);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                    }
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const int mode = map_cpy_mode(src0->type, op->type);
            if (mode < 0) return GGML_STATUS_FAILED;
            kiln_gpu_buffer * bufs[2] = { bo0, bod };

            // Fast flat contiguous copy (4KB-aligned b128x4 mode=9, or 16B-aligned b128 mode=8)
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
                const uint64_t n_elems = static_cast<uint64_t>(ggml_nelements(op));
                if (n_elems == 0) return GGML_STATUS_SUCCESS;
                const uint64_t elem_sz = static_cast<uint64_t>(ggml_type_size(op->type));
                const uint64_t n_bytes = n_elems * elem_sz;
                if ((mode == 0 || mode == 5) && ((va0 | vad) & 3u) == 0u && n_bytes <= 0x7fffffffULL) {
                    if ((n_bytes & 4095u) == 0u) {
                        ggml_kiln::ka_cpy_2d_t ka = {};
                        ka.src_va = va0;
                        ka.dst_va = vad;
                        ka.mode   = 9u;
                        int rc = launch_async_locked(state, state->kernels.cpy_2d,
                                                     64u, static_cast<uint32_t>(n_bytes >> 12), 1u,
                                                     &ka, bufs, 2u, 4);
                        return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                    }
                    if ((n_bytes & 15u) == 0u) {
                        const uint32_t n16 = static_cast<uint32_t>(n_bytes >> 4);
                        ggml_kiln::ka_cpy_2d_t ka = {};
                        ka.src_va = va0;
                        ka.dst_va = vad;
                        ka.ne0    = n16;
                        ka.nb00   = 16u;
                        ka.nb0    = 16u;
                        ka.mode   = 8u;
                        int rc = launch_async_locked(state, state->kernels.cpy_2d,
                                                     64u, div_ceil_u32(n16, 64u), 1u,
                                                     &ka, bufs, 2u, 4);
                        return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                    }
                }
            }

            if (!ggml_are_same_shape(src0, op)) {
                const bool dst_contig = ggml_is_contiguous(op);
                if (ggml_is_contiguous(src0) && dst_contig) {
                    const uint32_t n = static_cast<uint32_t>(ggml_nelements(op));
                    if (n == 0) return GGML_STATUS_SUCCESS;
                    ggml_kiln::ka_cpy_2d_t ka = {};
                    ka.src_va = va0;
                    ka.dst_va = vad;
                    ka.ne0    = n;
                    ka.nb00   = static_cast<uint32_t>(ggml_type_size(src0->type));
                    ka.nb01   = 0u;
                    ka.nb0    = static_cast<uint32_t>(ggml_type_size(op->type));
                    ka.nb1    = 0u;
                    ka.mode   = static_cast<uint32_t>(mode);
                    int rc = launch_async_locked(state, state->kernels.cpy_2d,
                                                 64u, div_ceil_u32(n, 64u), 1u,
                                                 &ka, bufs, 2u, 1);
                    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                }
                // Non-contiguous src0 -> flat contiguous dst (e.g. CONT after PERMUTE/TRANSPOSE),
                // or 3D [ne0, ne1, ne2, 1] -> 2D row-strided [ne0*ne1, ne2, 1, 1] (op->nb[1] stride per slice).
                const uint32_t ne0 = static_cast<uint32_t>(src0->ne[0]);
                const uint32_t ne1 = static_cast<uint32_t>(src0->ne[1]);
                const uint32_t ne2 = static_cast<uint32_t>(src0->ne[2]);
                const uint32_t ne3 = static_cast<uint32_t>(src0->ne[3]);
                if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) return GGML_STATUS_SUCCESS;
                const uint64_t d_elem = ggml_type_size(op->type);
                const uint64_t slice_bytes = dst_contig
                    ? (static_cast<uint64_t>(ne0) * ne1 * d_elem)
                    : static_cast<uint64_t>(op->nb[1]);
                const uint64_t cube_bytes  = slice_bytes * ne2;
                const bool can_3d = fits_u32_size(src0->nb[2]) && fits_u32_size(slice_bytes);
                const bool can_4d = can_3d && (static_cast<uint64_t>(ne2) * ne3 <= 65535u) &&
                                    fits_u32_size(src0->nb[3]) && fits_u32_size(cube_bytes);
                // Fast 16x16 LDS coalesced transpose when src dim1 is contiguous F32
                if (can_3d && src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                    src0->nb[1] == sizeof(float) && src0->nb[0] > sizeof(float) &&
                    ne0 >= 8u && ne1 >= 8u) {
                    if (can_4d && ne3 > 1u) {
                        ggml_kiln::ka_cpy_2d_t ka = {};
                        ka.src_va = va0;
                        ka.dst_va = vad;
                        ka.ne0    = ne0;
                        ka.nb00   = static_cast<uint32_t>(src0->nb[0]);
                        ka.nb01   = ne1;
                        ka.nb0    = static_cast<uint32_t>(d_elem);
                        ka.nb1    = static_cast<uint32_t>(ne0 * d_elem);
                        ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                        ka.nb2    = static_cast<uint32_t>(slice_bytes);
                        ka.ne2    = ne2;
                        ka.nb03   = static_cast<uint32_t>(src0->nb[3]);
                        ka.nb3    = static_cast<uint32_t>(cube_bytes);
                        int rc = launch_async_locked(state, state->kernels.cpy_transpose_f32,
                                                     256u, div_ceil_u32(ne0, 16u), div_ceil_u32(ne1, 16u),
                                                     &ka, bufs, 2u, 4, ne2 * ne3);
                        return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                    }
                    int tbar = 4;
                    uint64_t dst_off = 0;
                    for (int64_t i3 = 0; i3 < src0->ne[3]; ++i3) {
                        ggml_kiln::ka_cpy_2d_t ka = {};
                        ka.src_va = va0 + static_cast<uint64_t>(i3) * src0->nb[3];
                        ka.dst_va = vad + dst_off;
                        ka.ne0    = ne0;
                        ka.nb00   = static_cast<uint32_t>(src0->nb[0]);
                        ka.nb01   = ne1;
                        ka.nb0    = static_cast<uint32_t>(d_elem);
                        ka.nb1    = static_cast<uint32_t>(ne0 * d_elem);
                        ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                        ka.nb2    = static_cast<uint32_t>(slice_bytes);
                        int rc = launch_async_locked(state, state->kernels.cpy_transpose_f32,
                                                     256u, div_ceil_u32(ne0, 16u), div_ceil_u32(ne1, 16u),
                                                     &ka, bufs, 2u, tbar, ne2);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        tbar = 0;
                        dst_off += cube_bytes;
                    }
                    return GGML_STATUS_SUCCESS;
                }
                const bool swap_small_f32 =
                    (mode == 0 && ne0 >= 2u && ne0 <= 15u && ne1 >= 32u &&
                     fits_u32_size(src0->nb[0]) && fits_u32_size(src0->nb[1]) &&
                     static_cast<uint64_t>(ne1) * src0->nb[1] <= 0x7fffffffULL &&
                     static_cast<uint64_t>(ne1) * (ne0 * d_elem) <= 0x7fffffffULL);
                if (swap_small_f32 && can_3d) {
                    if (can_4d && ne3 > 1u) {
                        ggml_kiln::ka_cpy_2d_t ka = {};
                        ka.src_va = va0;
                        ka.dst_va = vad;
                        ka.ne0    = ne1;
                        ka.nb00   = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb01   = static_cast<uint32_t>(src0->nb[0]);
                        ka.nb0    = static_cast<uint32_t>(ne0 * d_elem);
                        ka.nb1    = static_cast<uint32_t>(d_elem);
                        ka.mode   = 10u;
                        ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                        ka.nb2    = static_cast<uint32_t>(slice_bytes);
                        ka.ne2    = ne2;
                        ka.nb03   = static_cast<uint32_t>(src0->nb[3]);
                        ka.nb3    = static_cast<uint32_t>(cube_bytes);
                        ka.pad    = ne0;
                        int rc = launch_async_locked(state, state->kernels.cpy_2d,
                                                     64u, div_ceil_u32(ne1, 64u), 1u,
                                                     &ka, bufs, 2u, 4, ne2 * ne3);
                        return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                    }
                    int sbar = 4;
                    uint64_t sdst_off = 0;
                    for (int64_t i3 = 0; i3 < src0->ne[3]; ++i3) {
                        ggml_kiln::ka_cpy_2d_t ka = {};
                        ka.src_va = va0 + static_cast<uint64_t>(i3) * src0->nb[3];
                        ka.dst_va = vad + sdst_off;
                        ka.ne0    = ne1;
                        ka.nb00   = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb01   = static_cast<uint32_t>(src0->nb[0]);
                        ka.nb0    = static_cast<uint32_t>(ne0 * d_elem);
                        ka.nb1    = static_cast<uint32_t>(d_elem);
                        ka.mode   = 10u;
                        ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                        ka.nb2    = static_cast<uint32_t>(slice_bytes);
                        ka.pad    = ne0;
                        int rc = launch_async_locked(state, state->kernels.cpy_2d,
                                                     64u, div_ceil_u32(ne1, 64u), 1u,
                                                     &ka, bufs, 2u, sbar, ne2);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        sbar = 0;
                        sdst_off += cube_bytes;
                    }
                    return GGML_STATUS_SUCCESS;
                }
                const bool vec16_ns =
                    ((mode == 0 && src0->nb[0] == 4 && (ne0 & 3u) == 0u) ||
                     (mode == 5 && src0->nb[0] == 2 && (ne0 & 7u) == 0u)) &&
                    ((va0 | vad | src0->nb[1] | src0->nb[2] | src0->nb[3] | slice_bytes | cube_bytes) & 3u) == 0u;
                const uint32_t ns_ne0  = vec16_ns ? (mode == 0 ? (ne0 >> 2) : (ne0 >> 3)) : ne0;
                const uint32_t ns_nb00 = vec16_ns ? 16u : static_cast<uint32_t>(src0->nb[0]);
                const uint32_t ns_nb0  = vec16_ns ? 16u : static_cast<uint32_t>(d_elem);
                const uint32_t ns_mode = vec16_ns ? 8u  : static_cast<uint32_t>(mode);
                if (can_4d && ne3 > 1u) {
                    ggml_kiln::ka_cpy_2d_t ka = {};
                    ka.src_va = va0;
                    ka.dst_va = vad;
                    ka.ne0    = ns_ne0;
                    ka.nb00   = ns_nb00;
                    ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb0    = ns_nb0;
                    ka.nb1    = static_cast<uint32_t>(ne0 * d_elem);
                    ka.mode   = ns_mode;
                    ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                    ka.nb2    = static_cast<uint32_t>(slice_bytes);
                    ka.ne2    = ne2;
                    ka.nb03   = static_cast<uint32_t>(src0->nb[3]);
                    ka.nb3    = static_cast<uint32_t>(cube_bytes);
                    int rc = launch_async_locked(state, state->kernels.cpy_2d,
                                                 64u, div_ceil_u32(ns_ne0, 64u), ne1,
                                                 &ka, bufs, 2u, 4, ne2 * ne3);
                    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                }
                int barrier = 4;
                uint64_t dst_off = 0;
                for (int64_t i3 = 0; i3 < src0->ne[3]; ++i3) {
                    if (can_3d) {
                        ggml_kiln::ka_cpy_2d_t ka = {};
                        ka.src_va = va0 + static_cast<uint64_t>(i3) * src0->nb[3];
                        ka.dst_va = vad + dst_off;
                        ka.ne0    = ns_ne0;
                        ka.nb00   = ns_nb00;
                        ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb0    = ns_nb0;
                        ka.nb1    = static_cast<uint32_t>(ne0 * d_elem);
                        ka.mode   = ns_mode;
                        ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                        ka.nb2    = static_cast<uint32_t>(slice_bytes);
                        int rc = launch_async_locked(state, state->kernels.cpy_2d,
                                                     64u, div_ceil_u32(ns_ne0, 64u), ne1,
                                                     &ka, bufs, 2u, barrier, ne2);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                        dst_off += slice_bytes * ne2;
                    } else {
                        for (int64_t i2 = 0; i2 < src0->ne[2]; ++i2) {
                            ggml_kiln::ka_cpy_2d_t ka = {};
                            ka.src_va = va0 + static_cast<uint64_t>(i2) * src0->nb[2] +
                                              static_cast<uint64_t>(i3) * src0->nb[3];
                            ka.dst_va = vad + dst_off;
                            ka.ne0    = ns_ne0;
                            ka.nb00   = ns_nb00;
                            ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                            ka.nb0    = ns_nb0;
                            ka.nb1    = static_cast<uint32_t>(ne0 * d_elem);
                            ka.mode   = ns_mode;
                            int rc = launch_async_locked(state, state->kernels.cpy_2d,
                                                         64u, div_ceil_u32(ns_ne0, 64u), ne1,
                                                         &ka, bufs, 2u, barrier);
                            if (rc != 0) return GGML_STATUS_FAILED;
                            barrier = 0;
                            dst_off += slice_bytes;
                        }
                    }
                }
                return GGML_STATUS_SUCCESS;
            }

            uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            uint32_t ne3 = static_cast<uint32_t>(op->ne[3]);
            if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) return GGML_STATUS_SUCCESS;
            size_t s_nb00 = src0->nb[0], s_nb01 = src0->nb[1], s_nb02 = src0->nb[2], s_nb03 = src0->nb[3];
            size_t d_nb0  = op->nb[0],   d_nb1  = op->nb[1],   d_nb2  = op->nb[2],   d_nb3  = op->nb[3];
            // Squeeze unit inner dimension (e.g. [1, 2304, 512, 1] -> [2304, 512, 1, 1])
            // so all 64 threads/WG are active instead of 1/64.
            if (ne0 == 1u && ne1 > 1u &&
                fits_u32_size(s_nb01) && fits_u32_size(s_nb02) && fits_u32_size(d_nb1) && fits_u32_size(d_nb2) &&
                static_cast<uint64_t>(ne1) * s_nb01 <= 0x7fffffffULL &&
                static_cast<uint64_t>(ne1) * d_nb1  <= 0x7fffffffULL) {
                ne0 = ne1; ne1 = ne2; ne2 = ne3; ne3 = 1u;
                s_nb00 = s_nb01; s_nb01 = s_nb02; s_nb02 = s_nb03; s_nb03 = 0u;
                d_nb0  = d_nb1;  d_nb1  = d_nb2;  d_nb2  = d_nb3;  d_nb3  = 0u;
            }
            const bool can_3d = fits_u32_size(s_nb02) && fits_u32_size(d_nb2);
            const bool can_4d = can_3d && (ne3 > 1u) && (static_cast<uint64_t>(ne2) * ne3 <= 65535u) &&
                                fits_u32_size(s_nb03) && fits_u32_size(d_nb3);
            // Fast 16x16 LDS coalesced transpose for CONT(TRANSPOSE/PERMUTE) F32 where src dim1 is contiguous
            if (can_3d && src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                s_nb01 == sizeof(float) && d_nb0 == sizeof(float) && s_nb00 > sizeof(float) &&
                ne0 >= 8u && ne1 >= 8u) {
                int tbar = 4;
                if (can_4d) {
                    ggml_kiln::ka_cpy_2d_t ka = {};
                    ka.src_va = va0;
                    ka.dst_va = vad;
                    ka.ne0    = ne0;
                    ka.nb00   = static_cast<uint32_t>(s_nb00);
                    ka.nb01   = ne1; // ne1 passed in nb01 slot for cpy_transpose_f32
                    ka.nb0    = static_cast<uint32_t>(d_nb0);
                    ka.nb1    = static_cast<uint32_t>(d_nb1);
                    ka.nb02   = static_cast<uint32_t>(s_nb02);
                    ka.nb2    = static_cast<uint32_t>(d_nb2);
                    ka.ne2    = ne2;
                    ka.nb03   = static_cast<uint32_t>(s_nb03);
                    ka.nb3    = static_cast<uint32_t>(d_nb3);
                    int rc = launch_async_locked(state, state->kernels.cpy_transpose_f32,
                                                 256u, div_ceil_u32(ne0, 16u), div_ceil_u32(ne1, 16u),
                                                 &ka, bufs, 2u, tbar, ne2 * ne3);
                    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                }
                for (uint32_t i3 = 0; i3 < ne3; ++i3) {
                    ggml_kiln::ka_cpy_2d_t ka = {};
                    ka.src_va = va0 + static_cast<uint64_t>(i3) * s_nb03;
                    ka.dst_va = vad + static_cast<uint64_t>(i3) * d_nb3;
                    ka.ne0    = ne0;
                    ka.nb00   = static_cast<uint32_t>(s_nb00);
                    ka.nb01   = ne1;
                    ka.nb0    = static_cast<uint32_t>(d_nb0);
                    ka.nb1    = static_cast<uint32_t>(d_nb1);
                    ka.nb02   = static_cast<uint32_t>(s_nb02);
                    ka.nb2    = static_cast<uint32_t>(d_nb2);
                    int rc = launch_async_locked(state, state->kernels.cpy_transpose_f32,
                                                 256u, div_ceil_u32(ne0, 16u), div_ceil_u32(ne1, 16u),
                                                 &ka, bufs, 2u, tbar, ne2);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    tbar = 0;
                }
                return GGML_STATUS_SUCCESS;
            }
            // Swapped-axis F32 copy for tiny ne0 (2..15) and large ne1 (e.g. [2..5, 2304, 512]):
            // 64 threads parallelize along ne1 for 100% SIMD utilization & coalesced dim1 loads.
            if (can_3d && mode == 0 && ne0 >= 2u && ne0 <= 15u && ne1 >= 32u &&
                fits_u32_size(s_nb00) && fits_u32_size(s_nb01) &&
                fits_u32_size(d_nb0)  && fits_u32_size(d_nb1) &&
                static_cast<uint64_t>(ne1) * s_nb01 <= 0x7fffffffULL &&
                static_cast<uint64_t>(ne1) * d_nb1  <= 0x7fffffffULL) {
                if (can_4d) {
                    ggml_kiln::ka_cpy_2d_t ka = {};
                    ka.src_va = va0;
                    ka.dst_va = vad;
                    ka.ne0    = ne1;
                    ka.nb00   = static_cast<uint32_t>(s_nb01);
                    ka.nb01   = static_cast<uint32_t>(s_nb00);
                    ka.nb0    = static_cast<uint32_t>(d_nb1);
                    ka.nb1    = static_cast<uint32_t>(d_nb0);
                    ka.mode   = 10u;
                    ka.nb02   = static_cast<uint32_t>(s_nb02);
                    ka.nb2    = static_cast<uint32_t>(d_nb2);
                    ka.ne2    = ne2;
                    ka.nb03   = static_cast<uint32_t>(s_nb03);
                    ka.nb3    = static_cast<uint32_t>(d_nb3);
                    ka.pad    = ne0;
                    int rc = launch_async_locked(state, state->kernels.cpy_2d,
                                                 64u, div_ceil_u32(ne1, 64u), 1u,
                                                 &ka, bufs, 2u, 4, ne2 * ne3);
                    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                }
                int sbar = 4;
                for (uint32_t i3 = 0; i3 < ne3; ++i3) {
                    ggml_kiln::ka_cpy_2d_t ka = {};
                    ka.src_va = va0 + static_cast<uint64_t>(i3) * s_nb03;
                    ka.dst_va = vad + static_cast<uint64_t>(i3) * d_nb3;
                    ka.ne0    = ne1;
                    ka.nb00   = static_cast<uint32_t>(s_nb01);
                    ka.nb01   = static_cast<uint32_t>(s_nb00);
                    ka.nb0    = static_cast<uint32_t>(d_nb1);
                    ka.nb1    = static_cast<uint32_t>(d_nb0);
                    ka.mode   = 10u;
                    ka.nb02   = static_cast<uint32_t>(s_nb02);
                    ka.nb2    = static_cast<uint32_t>(d_nb2);
                    ka.pad    = ne0;
                    int rc = launch_async_locked(state, state->kernels.cpy_2d,
                                                 64u, div_ceil_u32(ne1, 64u), 1u,
                                                 &ka, bufs, 2u, sbar, ne2);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    sbar = 0;
                }
                return GGML_STATUS_SUCCESS;
            }
            const bool vec16_2d =
                ((mode == 0 && s_nb00 == 4 && d_nb0 == 4 && (ne0 & 3u) == 0u) ||
                 (mode == 5 && s_nb00 == 2 && d_nb0 == 2 && (ne0 & 7u) == 0u)) &&
                ((va0 | vad | s_nb01 | d_nb1 | s_nb02 | d_nb2 | s_nb03 | d_nb3) & 3u) == 0u;
            const uint32_t c_ne0  = vec16_2d ? (mode == 0 ? (ne0 >> 2) : (ne0 >> 3)) : ne0;
            const uint32_t c_nb00 = vec16_2d ? 16u : static_cast<uint32_t>(s_nb00);
            const uint32_t c_nb0  = vec16_2d ? 16u : static_cast<uint32_t>(d_nb0);
            const uint32_t c_mode = vec16_2d ? 8u  : static_cast<uint32_t>(mode);
            if (can_4d) {
                ggml_kiln::ka_cpy_2d_t ka = {};
                ka.src_va = va0;
                ka.dst_va = vad;
                ka.ne0    = c_ne0;
                ka.nb00   = c_nb00;
                ka.nb01   = static_cast<uint32_t>(s_nb01);
                ka.nb0    = c_nb0;
                ka.nb1    = static_cast<uint32_t>(d_nb1);
                ka.mode   = c_mode;
                ka.nb02   = static_cast<uint32_t>(s_nb02);
                ka.nb2    = static_cast<uint32_t>(d_nb2);
                ka.ne2    = ne2;
                ka.nb03   = static_cast<uint32_t>(s_nb03);
                ka.nb3    = static_cast<uint32_t>(d_nb3);
                int rc = launch_async_locked(state, state->kernels.cpy_2d,
                                             64u, div_ceil_u32(c_ne0, 64u), ne1,
                                             &ka, bufs, 2u, 4, ne2 * ne3);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            int barrier = 4;
            for (uint32_t i3 = 0; i3 < ne3; ++i3) {
                if (can_3d) {
                    ggml_kiln::ka_cpy_2d_t ka = {};
                    ka.src_va = va0 + static_cast<uint64_t>(i3) * s_nb03;
                    ka.dst_va = vad + static_cast<uint64_t>(i3) * d_nb3;
                    ka.ne0    = c_ne0;
                    ka.nb00   = c_nb00;
                    ka.nb01   = static_cast<uint32_t>(s_nb01);
                    ka.nb0    = c_nb0;
                    ka.nb1    = static_cast<uint32_t>(d_nb1);
                    ka.mode   = c_mode;
                    ka.nb02   = static_cast<uint32_t>(s_nb02);
                    ka.nb2    = static_cast<uint32_t>(d_nb2);
                    int rc = launch_async_locked(state, state->kernels.cpy_2d,
                                                 64u, div_ceil_u32(c_ne0, 64u), ne1,
                                                 &ka, bufs, 2u, barrier, ne2);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                } else {
                    for (uint32_t i2 = 0; i2 < ne2; ++i2) {
                        ggml_kiln::ka_cpy_2d_t ka = {};
                        ka.src_va = va0 + static_cast<uint64_t>(i2) * s_nb02 +
                                          static_cast<uint64_t>(i3) * s_nb03;
                        ka.dst_va = vad + static_cast<uint64_t>(i2) * d_nb2 +
                                          static_cast<uint64_t>(i3) * d_nb3;
                        ka.ne0    = c_ne0;
                        ka.nb00   = c_nb00;
                        ka.nb01   = static_cast<uint32_t>(s_nb01);
                        ka.nb0    = c_nb0;
                        ka.nb1    = static_cast<uint32_t>(d_nb1);
                        ka.mode   = c_mode;

                        int rc = launch_async_locked(state, state->kernels.cpy_2d,
                                                     64u, div_ceil_u32(c_ne0, 64u), ne1,
                                                     &ka, bufs, 2u, barrier);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                    }
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_GET_ROWS: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            uint64_t va0 = 0, va1 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bo1 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) ||
                !resolve_tensor_va(src1, va1, bo1) ||
                !resolve_tensor_va(op,   vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const int src_type = map_get_rows_type(src0->type);
            if (src_type < 0) return GGML_STATUS_FAILED;

            const uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            if (ne0 == 0 || ne1 == 0 || ne2 == 0) return GGML_STATUS_SUCCESS;

            kiln_gpu_buffer * bufs[3] = { bo0, bo1, bod };
            const bool can_3d = (src0->ne[2] == 1 || src0->ne[2] == op->ne[2]) &&
                                fits_u32_size(src0->nb[2]) && fits_u32_size(src1->nb[1]) && fits_u32_size(op->nb[2]);
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                if (can_3d) {
                    ggml_kiln::ka_get_rows_t ka = {};
                    ka.src0_va  = va0 + static_cast<uint64_t>(i3 % src0->ne[3]) * src0->nb[3];
                    ka.src1_va  = va1 + static_cast<uint64_t>(i3) * src1->nb[2];
                    ka.dst_va   = vad + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0      = ne0;
                    ka.nb01     = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb10     = static_cast<uint32_t>(src1->nb[0]);
                    ka.nb1      = static_cast<uint32_t>(op->nb[1]);
                    ka.src_type = static_cast<uint32_t>(src_type);
                    ka.nb02     = (src0->ne[2] == 1) ? 0u : static_cast<uint32_t>(src0->nb[2]);
                    ka.nb11     = static_cast<uint32_t>(src1->nb[1]);
                    ka.nb2      = static_cast<uint32_t>(op->nb[2]);
                    int rc = launch_async_locked(state, state->kernels.get_rows,
                                                 64u, div_ceil_u32(ne0, 64u), ne1,
                                                 &ka, bufs, 3u, barrier, ne2);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                    continue;
                }
                for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                    ggml_kiln::ka_get_rows_t ka = {};
                    ka.src0_va  = va0 + static_cast<uint64_t>(i2 % src0->ne[2]) * src0->nb[2] +
                                        static_cast<uint64_t>(i3 % src0->ne[3]) * src0->nb[3];
                    ka.src1_va  = va1 + static_cast<uint64_t>(i2) * src1->nb[1] +
                                        static_cast<uint64_t>(i3) * src1->nb[2];
                    ka.dst_va   = vad + static_cast<uint64_t>(i2) * op->nb[2] +
                                        static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0      = ne0;
                    ka.nb01     = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb10     = static_cast<uint32_t>(src1->nb[0]);
                    ka.nb1      = static_cast<uint32_t>(op->nb[1]);
                    ka.src_type = static_cast<uint32_t>(src_type);

                    int rc = launch_async_locked(state, state->kernels.get_rows,
                                                 64u, div_ceil_u32(ne0, 64u), ne1,
                                                 &ka, bufs, 3u, barrier);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_SET_ROWS: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            uint64_t va0 = 0, va1 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bo1 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) ||
                !resolve_tensor_va(src1, va1, bo1) ||
                !resolve_tensor_va(op,   vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const int dst_type = map_set_rows_type(op->type);
            if (dst_type < 0) return GGML_STATUS_FAILED;

            const uint32_t ne0 = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t nr  = static_cast<uint32_t>(src0->ne[1]);
            if (ne0 == 0 || nr == 0) return GGML_STATUS_SUCCESS;

            kiln_gpu_buffer * bufs[3] = { bo0, bo1, bod };
            const uint32_t max_nr = state->is_gfx12 ? 65535u : UINT32_MAX;
            int barrier = 1;
            for (int64_t i3 = 0; i3 < src0->ne[3]; ++i3) {
                for (int64_t i2 = 0; i2 < src0->ne[2]; ++i2) {
                    const uint64_t base0 = va0 + static_cast<uint64_t>(i2) * src0->nb[2] +
                                                 static_cast<uint64_t>(i3) * src0->nb[3];
                    const uint64_t base1 = va1 + static_cast<uint64_t>(i2 % src1->ne[1]) * src1->nb[1] +
                                                 static_cast<uint64_t>(i3 % src1->ne[2]) * src1->nb[2];
                    const uint64_t based = vad + static_cast<uint64_t>(i2) * op->nb[2] +
                                                 static_cast<uint64_t>(i3) * op->nb[3];
                    for (uint32_t r0 = 0; r0 < nr; ) {
                        const uint32_t chunk = std::min(nr - r0, max_nr);
                        ggml_kiln::ka_set_rows_t ka = {};
                        ka.src0_va  = base0 + static_cast<uint64_t>(r0) * src0->nb[1];
                        ka.src1_va  = base1 + static_cast<uint64_t>(r0) * src1->nb[0];
                        ka.dst_va   = based;
                        ka.ne0      = ne0;
                        ka.nb01     = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb10     = static_cast<uint32_t>(src1->nb[0]);
                        ka.nb1      = static_cast<uint32_t>(op->nb[1]);
                        ka.dst_type = static_cast<uint32_t>(dst_type);

                        int rc = launch_async_locked(state, state->kernels.set_rows,
                                                     64u, div_ceil_u32(ne0, 64u), chunk,
                                                     &ka, bufs, 3u, barrier);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                        r0 += chunk;
                    }
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * pos  = op->src[1];
            const struct ggml_tensor * ff   = op->src[2];
            uint64_t va0 = 0, vap = 0, vaf = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bop = nullptr, * bof = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) ||
                !resolve_tensor_va(pos,  vap, bop) ||
                !resolve_tensor_va(op,   vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            if (ff && !resolve_tensor_va(ff, vaf, bof)) {
                return GGML_STATUS_FAILED;
            }

            const int32_t n_dims     = ggml_get_op_params_i32(op, 1);
            const int32_t mode       = ggml_get_op_params_i32(op, 2);
            const int32_t n_ctx_orig = ggml_get_op_params_i32(op, 4);
            const float freq_base    = ggml_get_op_params_f32(op, 5);
            const float freq_scale   = ggml_get_op_params_f32(op, 6);
            const float ext_factor   = ggml_get_op_params_f32(op, 7);
            const float attn_factor  = ggml_get_op_params_f32(op, 8);
            const float beta_fast    = ggml_get_op_params_f32(op, 9);
            const float beta_slow    = ggml_get_op_params_f32(op, 10);
            int32_t sections[4]      = { 0, 0, 0, 0 };
            std::memcpy(sections, op->op_params + 11, sizeof(sections));
            const int32_t n_offs     = ggml_get_op_params_i32(op, 15);

            float corr_dims[2] = { 0.0f, 0.0f };
            ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(op), corr_dims);

            const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_dims));
            const float log2_theta_scale = std::log2(theta_scale);
            float mscale = attn_factor;
            if (ext_factor != 0.0f) {
                mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
            }
            const float corr_inv_span = 1.0f / std::max(0.001f, corr_dims[1] - corr_dims[0]);

            const uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            if (ne0 == 0 || ne1 == 0 || ne2 == 0) return GGML_STATUS_SUCCESS;

            kiln_gpu_buffer * bufs[4] = { bo0, bop, bof, bod };
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                ggml_kiln::ka_rope_t ka = {};
                ka.src_va           = va0 + static_cast<uint64_t>(i3) * src0->nb[3];
                ka.pos_va           = vap;
                ka.ff_va            = vaf;
                ka.dst_va           = vad + static_cast<uint64_t>(i3) * op->nb[3];
                ka.ne0              = ne0;
                ka.n_dims           = static_cast<uint32_t>(n_dims);
                ka.nb01             = static_cast<uint32_t>(src0->nb[1]);
                ka.nb02             = static_cast<uint32_t>(src0->nb[2]);
                ka.nb1              = static_cast<uint32_t>(op->nb[1]);
                ka.nb2              = static_cast<uint32_t>(op->nb[2]);
                ka.mode             = static_cast<uint32_t>(mode);
                ka.has_ff           = ff ? 1u : 0u;
                ka.log2_theta_scale = log2_theta_scale;
                ka.freq_scale       = freq_scale;
                ka.ext_factor       = ext_factor;
                ka.mscale           = mscale;
                ka.corr_low         = corr_dims[0];
                ka.corr_inv_span    = corr_inv_span;
                ka.ne2              = ne2;
                ka.sec0             = static_cast<uint32_t>(sections[0]);
                ka.sec1             = static_cast<uint32_t>(sections[1]);
                ka.sec2             = static_cast<uint32_t>(sections[2]);
                ka.sec3             = static_cast<uint32_t>(sections[3]);
                ka.pad0             = (static_cast<uint32_t>(n_offs) << 1) |
                                      (op->op == GGML_OP_ROPE_BACK ? 1u : 0u);

                int rc = launch_async_locked(state, state->kernels.rope_f32,
                                             64u, div_ceil_u32(ne0 / 2u, 64u), ne1,
                                             &ka, bufs, 4u, barrier, ne2);
                if (rc != 0) return GGML_STATUS_FAILED;
                barrier = 0;
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_L2_NORM: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            const float eps = ggml_get_op_params_f32(op, 0);
            kiln_gpu_buffer * bufs[2] = { bo0, bod };
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
                const int64_t nrows = ggml_nrows(op);
                if (nrows <= 0 || ne0 == 0) return GGML_STATUS_SUCCESS;
                if (fits_u32(nrows)) {
                    ggml_kiln::ka_l2_norm_t ka = {};
                    ka.src_va = va0;
                    ka.dst_va = vad;
                    ka.ne0    = ne0;
                    ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                    ka.eps    = eps;
                    int rc = launch_async_locked(state, state->kernels.l2_norm_f32,
                                                 64u, static_cast<uint32_t>(nrows), 1u,
                                                 &ka, bufs, 2u, 1);
                    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                }
            }
            const uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            if (ne0 == 0 || ne1 == 0 || ne2 == 0) return GGML_STATUS_SUCCESS;
            const bool can_3d = fits_u32_size(src0->nb[2]) && fits_u32_size(op->nb[2]);
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                if (can_3d) {
                    ggml_kiln::ka_l2_norm_t ka = {};
                    ka.src_va = va0 + static_cast<uint64_t>(i3) * src0->nb[3];
                    ka.dst_va = vad + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0    = ne0;
                    ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                    ka.eps    = eps;
                    ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                    ka.nb2    = static_cast<uint32_t>(op->nb[2]);
                    int rc = launch_async_locked(state, state->kernels.l2_norm_f32,
                                                 64u, ne1, ne2, &ka, bufs, 2u, barrier);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                } else {
                    for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                        ggml_kiln::ka_l2_norm_t ka = {};
                        ka.src_va = va0 + static_cast<uint64_t>(i2) * src0->nb[2] +
                                          static_cast<uint64_t>(i3) * src0->nb[3];
                        ka.dst_va = vad + static_cast<uint64_t>(i2) * op->nb[2] +
                                          static_cast<uint64_t>(i3) * op->nb[3];
                        ka.ne0    = ne0;
                        ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                        ka.eps    = eps;
                        int rc = launch_async_locked(state, state->kernels.l2_norm_f32,
                                                     64u, ne1, 1u, &ka, bufs, 2u, barrier);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                    }
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_ARGMAX: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t ne0 = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(src0->ne[1]);
            if (ne0 == 0 || ne1 == 0) return GGML_STATUS_SUCCESS;
            ggml_kiln::ka_sum_rows_t ka = {};
            ka.src_va = va0;
            ka.dst_va = vad;
            ka.ne0    = ne0;
            ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
            ka.nb1    = 4u;
            kiln_gpu_buffer * bufs[2] = { bo0, bod };
            int rc = launch_async_locked(state, state->kernels.argmax_f32,
                                         256u, ne1, 1u, &ka, bufs, 2u, 4);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t ne0 = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            const uint32_t ne3 = static_cast<uint32_t>(op->ne[3]);
            const uint32_t is_mean = (op->op == GGML_OP_MEAN) ? 1u : 0u;
            if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) return GGML_STATUS_SUCCESS;
            kiln_gpu_buffer * bufs[2] = { bo0, bod };
            const bool can_3d = fits_u32_size(src0->nb[2]) && fits_u32_size(op->nb[2]);
            if (can_3d && ne3 > 1u && (static_cast<uint64_t>(ne2) * ne3 <= 65535u) &&
                src0->nb[3] == static_cast<size_t>(ne2) * src0->nb[2] &&
                op->nb[3]   == static_cast<size_t>(ne2) * op->nb[2]) {
                ggml_kiln::ka_sum_rows_t ka = {};
                ka.src_va = va0;
                ka.dst_va = vad;
                ka.ne0    = ne0;
                ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                ka.pad    = is_mean;
                ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                ka.nb2    = static_cast<uint32_t>(op->nb[2]);
                int rc = launch_async_locked(state, state->kernels.sum_rows_f32,
                                             64u, ne1, ne2 * ne3, &ka, bufs, 2u, 1);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                if (can_3d) {
                    ggml_kiln::ka_sum_rows_t ka = {};
                    ka.src_va = va0 + static_cast<uint64_t>(i3) * src0->nb[3];
                    ka.dst_va = vad + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0    = ne0;
                    ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                    ka.pad    = is_mean;
                    ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                    ka.nb2    = static_cast<uint32_t>(op->nb[2]);
                    int rc = launch_async_locked(state, state->kernels.sum_rows_f32,
                                                 64u, ne1, ne2, &ka, bufs, 2u, barrier);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                } else {
                    for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                        ggml_kiln::ka_sum_rows_t ka = {};
                        ka.src_va = va0 + static_cast<uint64_t>(i2) * src0->nb[2] +
                                          static_cast<uint64_t>(i3) * src0->nb[3];
                        ka.dst_va = vad + static_cast<uint64_t>(i2) * op->nb[2] +
                                          static_cast<uint64_t>(i3) * op->nb[3];
                        ka.ne0    = ne0;
                        ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                        ka.pad    = is_mean;
                        int rc = launch_async_locked(state, state->kernels.sum_rows_f32,
                                                     64u, ne1, 1u, &ka, bufs, 2u, barrier);
                        if (rc != 0) return GGML_STATUS_FAILED;
                        barrier = 0;
                    }
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_CLAMP: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t n = static_cast<uint32_t>(ggml_nelements(op));
            if (n == 0) return GGML_STATUS_SUCCESS;
            ggml_kiln::ka_clamp_t ka = {};
            ka.src_va  = va0;
            ka.dst_va  = vad;
            ka.n       = n;
            ka.min_val = ggml_get_op_params_f32(op, 0);
            ka.max_val = ggml_get_op_params_f32(op, 1);
            kiln_gpu_buffer * bufs[2] = { bo0, bod };
            int rc = launch_async_locked(state, state->kernels.clamp_f32,
                                         64u, div_ceil_u32(n, 64u), 1u, &ka, bufs, 2u, 1);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_SSM_CONV: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            uint64_t va0 = 0, va1 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bo1 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) ||
                !resolve_tensor_va(src1, va1, bo1) ||
                !resolve_tensor_va(op,   vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t nc  = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t nr  = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t n_t = static_cast<uint32_t>(op->ne[1]);
            const uint32_t n_s = static_cast<uint32_t>(op->ne[2]);
            if (nr == 0 || n_t == 0 || n_s == 0) return GGML_STATUS_SUCCESS;
            ggml_kiln::ka_ssm_conv_t ka = {};
            ka.src0_va = va0;
            ka.src1_va = va1;
            ka.dst_va  = vad;
            ka.nc      = nc;
            ka.nr      = nr;
            ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
            ka.nb02    = static_cast<uint32_t>(src0->nb[2]);
            ka.nb11    = static_cast<uint32_t>(src1->nb[1]);
            ka.dst_nb1 = static_cast<uint32_t>(op->nb[1]);
            ka.dst_nb2 = static_cast<uint32_t>(op->nb[2]);
            ka.pad     = (src1->type == GGML_TYPE_F16) ? 1u : 0u;
            kiln_gpu_buffer * bufs[3] = { bo0, bo1, bod };
            if (n_t >= 4u && n_t < (1u << 31)) {
                ka.pad = (n_t << 1) | ((src1->type == GGML_TYPE_F16) ? 1u : 0u);
                int rc = launch_async_locked(state, state->kernels.ssm_conv_tile16_f32,
                                             256u, div_ceil_u32(nr, 16u), div_ceil_u32(n_t, 16u),
                                             &ka, bufs, 3u, 4, n_s);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            int rc = launch_async_locked(state, state->kernels.ssm_conv_f32,
                                         64u, div_ceil_u32(nr, 64u), n_t,
                                         &ka, bufs, 3u, 4, n_s);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_CONCAT: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            uint64_t va0 = 0, va1 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bo1 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) ||
                !resolve_tensor_va(src1, va1, bo1) ||
                !resolve_tensor_va(op,   vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const int mode = map_cpy_mode(src0->type, op->type);
            const int32_t dim = ggml_get_op_params_i32(op, 0);
            // Fast single-launch fused 3D concat for 32-bit F32/I32 along dim 0, 1, or 2
            if ((op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_I32) &&
                src0->type == op->type && src1->type == op->type &&
                dim >= 0 && dim <= 2 &&
                fits_u32(op->ne[0]) && fits_u32(op->ne[1]) && fits_u32(op->ne[2]) &&
                fits_u32_size(src0->nb[0]) && fits_u32_size(src0->nb[1]) && fits_u32_size(src0->nb[2]) &&
                fits_u32_size(src1->nb[0]) && fits_u32_size(src1->nb[1]) && fits_u32_size(src1->nb[2]) &&
                fits_u32_size(op->nb[0])   && fits_u32_size(op->nb[1])   && fits_u32_size(op->nb[2])) {
                const uint32_t ne0_d = static_cast<uint32_t>(op->ne[0]);
                const uint32_t ne1_d = static_cast<uint32_t>(op->ne[1]);
                const uint32_t ne2_d = static_cast<uint32_t>(op->ne[2]);
                const uint32_t ne3_d = static_cast<uint32_t>(op->ne[3]);
                if (ne0_d == 0 || ne1_d == 0 || ne2_d == 0 || ne3_d == 0) return GGML_STATUS_SUCCESS;
                kiln_gpu_buffer * bufs[3] = { bo0, bo1, bod };
                const bool can_4d = ne3_d > 1u &&
                                    (static_cast<uint64_t>(ne2_d) * ne3_d <= 65535u) &&
                                    fits_u32_size(src0->nb[3]) && fits_u32_size(src1->nb[3]) && fits_u32_size(op->nb[3]);
                int barrier = 4;
                if (can_4d) {
                    ggml_kiln::ka_concat_2d_t ka = {};
                    ka.src0_va = va0;
                    ka.src1_va = va1;
                    ka.dst_va  = vad;
                    ka.ne0_d   = ne0_d;
                    ka.split_n = static_cast<uint32_t>(src0->ne[dim]);
                    ka.dim     = static_cast<uint32_t>(dim);
                    ka.nb00    = static_cast<uint32_t>(src0->nb[0]);
                    ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb02    = static_cast<uint32_t>(src0->nb[2]);
                    ka.nb10    = static_cast<uint32_t>(src1->nb[0]);
                    ka.nb11    = static_cast<uint32_t>(src1->nb[1]);
                    ka.nb12    = static_cast<uint32_t>(src1->nb[2]);
                    ka.nb0     = static_cast<uint32_t>(op->nb[0]);
                    ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                    ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                    ka.ne2_d   = ne2_d;
                    ka.nb03    = static_cast<uint32_t>(src0->nb[3]);
                    ka.nb13    = static_cast<uint32_t>(src1->nb[3]);
                    ka.nb3     = static_cast<uint32_t>(op->nb[3]);
                    int rc = launch_async_locked(state, state->kernels.concat_2d_b32,
                                                 64u, div_ceil_u32(ne0_d, 64u), ne1_d,
                                                 &ka, bufs, 3u, barrier, ne2_d * ne3_d);
                    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                }
                for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                    ggml_kiln::ka_concat_2d_t ka = {};
                    ka.src0_va = va0 + static_cast<uint64_t>(i3) * src0->nb[3];
                    ka.src1_va = va1 + static_cast<uint64_t>(i3) * src1->nb[3];
                    ka.dst_va  = vad + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0_d   = ne0_d;
                    ka.split_n = static_cast<uint32_t>(src0->ne[dim]);
                    ka.dim     = static_cast<uint32_t>(dim);
                    ka.nb00    = static_cast<uint32_t>(src0->nb[0]);
                    ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb02    = static_cast<uint32_t>(src0->nb[2]);
                    ka.nb10    = static_cast<uint32_t>(src1->nb[0]);
                    ka.nb11    = static_cast<uint32_t>(src1->nb[1]);
                    ka.nb12    = static_cast<uint32_t>(src1->nb[2]);
                    ka.nb0     = static_cast<uint32_t>(op->nb[0]);
                    ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                    ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                    int rc = launch_async_locked(state, state->kernels.concat_2d_b32,
                                                 64u, div_ceil_u32(ne0_d, 64u), ne1_d,
                                                 &ka, bufs, 3u, barrier, ne2_d);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                }
                return GGML_STATUS_SUCCESS;
            }
            int barrier = 4;
            auto copy_part = [&](const struct ggml_tensor * src, uint64_t sva, kiln_gpu_buffer * sbo,
                                 int64_t off0, int64_t off1, int64_t off2, int64_t off3) -> bool {
                const uint32_t ne0 = static_cast<uint32_t>(src->ne[0]);
                const uint32_t ne1 = static_cast<uint32_t>(src->ne[1]);
                const uint32_t ne2 = static_cast<uint32_t>(src->ne[2]);
                const uint32_t ne3 = static_cast<uint32_t>(src->ne[3]);
                if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) return true;
                kiln_gpu_buffer * bufs[2] = { sbo, bod };
                const bool can_3d = fits_u32_size(src->nb[2]) && fits_u32_size(op->nb[2]);
                const uint64_t dst_base = vad + static_cast<uint64_t>(off0) * op->nb[0] +
                                                static_cast<uint64_t>(off1) * op->nb[1] +
                                                static_cast<uint64_t>(off2) * op->nb[2] +
                                                static_cast<uint64_t>(off3) * op->nb[3];
                if (can_3d && ne3 > 1u && (static_cast<uint64_t>(ne2) * ne3 <= 65535u) &&
                    fits_u32_size(src->nb[3]) && fits_u32_size(op->nb[3])) {
                    ggml_kiln::ka_cpy_2d_t ka = {};
                    ka.src_va = sva;
                    ka.dst_va = dst_base;
                    ka.ne0    = ne0;
                    ka.nb00   = static_cast<uint32_t>(src->nb[0]);
                    ka.nb01   = static_cast<uint32_t>(src->nb[1]);
                    ka.nb0    = static_cast<uint32_t>(op->nb[0]);
                    ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                    ka.mode   = static_cast<uint32_t>(mode);
                    ka.nb02   = static_cast<uint32_t>(src->nb[2]);
                    ka.nb2    = static_cast<uint32_t>(op->nb[2]);
                    ka.ne2    = ne2;
                    ka.nb03   = static_cast<uint32_t>(src->nb[3]);
                    ka.nb3    = static_cast<uint32_t>(op->nb[3]);
                    if (launch_async_locked(state, state->kernels.cpy_2d,
                                            64u, div_ceil_u32(ne0, 64u), ne1,
                                            &ka, bufs, 2u, barrier, ne2 * ne3) != 0) {
                        return false;
                    }
                    barrier = 0;
                    return true;
                }
                for (int64_t i3 = 0; i3 < src->ne[3]; ++i3) {
                    if (can_3d) {
                        ggml_kiln::ka_cpy_2d_t ka = {};
                        ka.src_va = sva + static_cast<uint64_t>(i3) * src->nb[3];
                        ka.dst_va = dst_base + static_cast<uint64_t>(i3) * op->nb[3];
                        ka.ne0    = ne0;
                        ka.nb00   = static_cast<uint32_t>(src->nb[0]);
                        ka.nb01   = static_cast<uint32_t>(src->nb[1]);
                        ka.nb0    = static_cast<uint32_t>(op->nb[0]);
                        ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                        ka.mode   = static_cast<uint32_t>(mode);
                        ka.nb02   = static_cast<uint32_t>(src->nb[2]);
                        ka.nb2    = static_cast<uint32_t>(op->nb[2]);
                        if (launch_async_locked(state, state->kernels.cpy_2d,
                                                64u, div_ceil_u32(ne0, 64u), ne1,
                                                &ka, bufs, 2u, barrier, ne2) != 0) {
                            return false;
                        }
                        barrier = 0;
                        continue;
                    }
                    for (int64_t i2 = 0; i2 < src->ne[2]; ++i2) {
                        ggml_kiln::ka_cpy_2d_t ka = {};
                        ka.src_va = sva + static_cast<uint64_t>(i2) * src->nb[2] +
                                          static_cast<uint64_t>(i3) * src->nb[3];
                        ka.dst_va = vad + static_cast<uint64_t>(off0) * op->nb[0] +
                                          static_cast<uint64_t>(off1) * op->nb[1] +
                                          static_cast<uint64_t>(i2 + off2) * op->nb[2] +
                                          static_cast<uint64_t>(i3 + off3) * op->nb[3];
                        ka.ne0    = ne0;
                        ka.nb00   = static_cast<uint32_t>(src->nb[0]);
                        ka.nb01   = static_cast<uint32_t>(src->nb[1]);
                        ka.nb0    = static_cast<uint32_t>(op->nb[0]);
                        ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                        ka.mode   = static_cast<uint32_t>(mode);
                        if (launch_async_locked(state, state->kernels.cpy_2d,
                                                64u, div_ceil_u32(ne0, 64u), ne1,
                                                &ka, bufs, 2u, barrier) != 0) {
                            return false;
                        }
                        barrier = 0;
                    }
                }
                return true;
            };
            if (!copy_part(src0, va0, bo0, 0, 0, 0, 0)) return GGML_STATUS_FAILED;
            if (!copy_part(src1, va1, bo1,
                           dim == 0 ? src0->ne[0] : 0,
                           dim == 1 ? src0->ne[1] : 0,
                           dim == 2 ? src0->ne[2] : 0,
                           dim == 3 ? src0->ne[3] : 0)) {
                return GGML_STATUS_FAILED;
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_REPEAT: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t dne0 = static_cast<uint32_t>(op->ne[0]);
            const uint32_t dne1 = static_cast<uint32_t>(op->ne[1]);
            const uint32_t dne2 = static_cast<uint32_t>(op->ne[2]);
            const uint32_t dne3 = static_cast<uint32_t>(op->ne[3]);
            if (dne0 == 0 || dne1 == 0 || dne2 == 0 || dne3 == 0) return GGML_STATUS_SUCCESS;
            const uint32_t elem_sz = static_cast<uint32_t>(ggml_type_size(op->type));
            kiln_gpu_buffer * bufs[2] = { bo0, bod };
            const bool can_3d = fits_u32_size(src0->nb[2]) && fits_u32_size(op->nb[2]);
            const bool can_4d = can_3d && dne3 > 1u && (static_cast<uint64_t>(dne2) * dne3 <= 65535u) &&
                                fits_u32_size(src0->nb[3]) && fits_u32_size(op->nb[3]);
            if (can_4d) {
                ggml_kiln::ka_repeat_2d_t ka = {};
                ka.src_va  = va0;
                ka.dst_va  = vad;
                ka.dst_ne0 = dne0;
                ka.src_ne0 = static_cast<uint32_t>(src0->ne[0]);
                ka.src_ne1 = static_cast<uint32_t>(src0->ne[1]);
                ka.nb00    = static_cast<uint32_t>(src0->nb[0]);
                ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                ka.nb0     = static_cast<uint32_t>(op->nb[0]);
                ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                ka.elem_sz = elem_sz;
                ka.src_ne2 = static_cast<uint32_t>(src0->ne[2]);
                ka.nb02    = static_cast<uint32_t>(src0->nb[2]);
                ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                ka.dst_ne2 = dne2;
                ka.src_ne3 = static_cast<uint32_t>(src0->ne[3]);
                ka.nb03    = static_cast<uint32_t>(src0->nb[3]);
                ka.nb3     = static_cast<uint32_t>(op->nb[3]);
                int rc = launch_async_locked(state, state->kernels.repeat_2d,
                                             64u, div_ceil_u32(dne0, 64u), dne1,
                                             &ka, bufs, 2u, 1, dne2 * dne3);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                if (can_3d) {
                    ggml_kiln::ka_repeat_2d_t ka = {};
                    ka.src_va  = va0 + static_cast<uint64_t>(i3 % src0->ne[3]) * src0->nb[3];
                    ka.dst_va  = vad + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.dst_ne0 = dne0;
                    ka.src_ne0 = static_cast<uint32_t>(src0->ne[0]);
                    ka.src_ne1 = static_cast<uint32_t>(src0->ne[1]);
                    ka.nb00    = static_cast<uint32_t>(src0->nb[0]);
                    ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb0     = static_cast<uint32_t>(op->nb[0]);
                    ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                    ka.elem_sz = elem_sz;
                    ka.src_ne2 = static_cast<uint32_t>(src0->ne[2]);
                    ka.nb02    = static_cast<uint32_t>(src0->nb[2]);
                    ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                    int rc = launch_async_locked(state, state->kernels.repeat_2d,
                                                 64u, div_ceil_u32(dne0, 64u), dne1,
                                                 &ka, bufs, 2u, barrier, dne2);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                    continue;
                }
                for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                    ggml_kiln::ka_repeat_2d_t ka = {};
                    ka.src_va  = va0 + static_cast<uint64_t>(i2 % src0->ne[2]) * src0->nb[2] +
                                       static_cast<uint64_t>(i3 % src0->ne[3]) * src0->nb[3];
                    ka.dst_va  = vad + static_cast<uint64_t>(i2) * op->nb[2] +
                                       static_cast<uint64_t>(i3) * op->nb[3];
                    ka.dst_ne0 = dne0;
                    ka.src_ne0 = static_cast<uint32_t>(src0->ne[0]);
                    ka.src_ne1 = static_cast<uint32_t>(src0->ne[1]);
                    ka.nb00    = static_cast<uint32_t>(src0->nb[0]);
                    ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb0     = static_cast<uint32_t>(op->nb[0]);
                    ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                    ka.elem_sz = elem_sz;
                    ka.src_ne2 = 1u;
                    int rc = launch_async_locked(state, state->kernels.repeat_2d,
                                                 64u, div_ceil_u32(dne0, 64u), dne1,
                                                 &ka, bufs, 2u, barrier);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_PAD: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const int32_t lp0 = ggml_get_op_params_i32(op, 0);
            const int32_t lp1 = ggml_get_op_params_i32(op, 2);
            const int32_t lp2 = ggml_get_op_params_i32(op, 4);
            const int32_t lp3 = ggml_get_op_params_i32(op, 6);
            const uint32_t dne0 = static_cast<uint32_t>(op->ne[0]);
            const uint32_t dne1 = static_cast<uint32_t>(op->ne[1]);
            const uint32_t dne2 = static_cast<uint32_t>(op->ne[2]);
            const uint32_t dne3 = static_cast<uint32_t>(op->ne[3]);
            if (dne0 == 0 || dne1 == 0 || dne2 == 0 || dne3 == 0) return GGML_STATUS_SUCCESS;
            kiln_gpu_buffer * bufs[2] = { bo0, bod };
            if ((static_cast<uint64_t>(dne2) * dne3 <= 65535u) &&
                fits_u32_size(src0->nb[2]) && fits_u32_size(src0->nb[3]) &&
                fits_u32_size(op->nb[2])   && fits_u32_size(op->nb[3])) {
                ggml_kiln::ka_pad_2d_t ka = {};
                ka.src_va  = va0;
                ka.dst_va  = vad;
                ka.dst_ne0 = dne0;
                ka.src_ne0 = static_cast<uint32_t>(src0->ne[0]);
                ka.src_ne1 = static_cast<uint32_t>(src0->ne[1]);
                ka.lp0     = static_cast<uint32_t>(lp0);
                ka.lp1     = static_cast<uint32_t>(lp1);
                ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                ka.ne2     = (dne3 > 1u) ? dne2 : 0u;
                ka.nb02    = static_cast<uint32_t>(src0->nb[2]);
                ka.nb03    = static_cast<uint32_t>(src0->nb[3]);
                ka.nb2     = static_cast<uint32_t>(op->nb[2]);
                ka.nb3     = static_cast<uint32_t>(op->nb[3]);
                ka.src_ne2 = static_cast<uint32_t>(src0->ne[2]);
                ka.lp2     = static_cast<uint32_t>(lp2);
                ka.src_ne3 = static_cast<uint32_t>(src0->ne[3]);
                ka.lp3     = static_cast<uint32_t>(lp3);
                int rc = launch_async_locked(state, state->kernels.pad_2d_f32,
                                             64u, div_ceil_u32(dne0, 64u), dne1,
                                             &ka, bufs, 2u, 1, dne2 * dne3);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                const bool ok3 = (i3 >= lp3) && (i3 < lp3 + src0->ne[3]);
                for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                    const bool ok2 = ok3 && (i2 >= lp2) && (i2 < lp2 + src0->ne[2]);
                    ggml_kiln::ka_pad_2d_t ka = {};
                    ka.src_va  = ok2 ? (va0 + static_cast<uint64_t>(i2 - lp2) * src0->nb[2] +
                                              static_cast<uint64_t>(i3 - lp3) * src0->nb[3])
                                     : va0;
                    ka.dst_va  = vad + static_cast<uint64_t>(i2) * op->nb[2] +
                                       static_cast<uint64_t>(i3) * op->nb[3];
                    ka.dst_ne0 = dne0;
                    ka.src_ne0 = ok2 ? static_cast<uint32_t>(src0->ne[0]) : 0u;
                    ka.src_ne1 = ok2 ? static_cast<uint32_t>(src0->ne[1]) : 0u;
                    ka.lp0     = static_cast<uint32_t>(lp0);
                    ka.lp1     = static_cast<uint32_t>(lp1);
                    ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb1     = static_cast<uint32_t>(op->nb[1]);
                    ka.src_ne2 = 1u;
                    ka.src_ne3 = 1u;
                    int rc = launch_async_locked(state, state->kernels.pad_2d_f32,
                                                 64u, div_ceil_u32(dne0, 64u), dne1,
                                                 &ka, bufs, 2u, barrier);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_ADD_ID: {
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const struct ggml_tensor * ids  = op->src[2];
            uint64_t va0 = 0, va1 = 0, vai = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bo1 = nullptr, * boi = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) ||
                !resolve_tensor_va(src1, va1, bo1) ||
                !resolve_tensor_va(ids,  vai, boi) ||
                !resolve_tensor_va(op,   vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            if (ne0 == 0 || ne1 == 0 || ne2 == 0) return GGML_STATUS_SUCCESS;
            ggml_kiln::ka_add_id_t ka = {};
            ka.src0_va = va0;
            ka.src1_va = va1;
            ka.ids_va  = vai;
            ka.dst_va  = vad;
            ka.ne0     = ne0;
            ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
            ka.nb02    = static_cast<uint32_t>(src0->nb[2]);
            ka.nb11    = static_cast<uint32_t>(src1->nb[1]);
            ka.ids_nb0 = static_cast<uint32_t>(ids->nb[0]);
            ka.ids_nb1 = static_cast<uint32_t>(ids->nb[1]);
            ka.dst_nb1 = static_cast<uint32_t>(op->nb[1]);
            ka.dst_nb2 = static_cast<uint32_t>(op->nb[2]);
            kiln_gpu_buffer * bufs[4] = { bo0, bo1, boi, bod };
            int rc = launch_async_locked(state, state->kernels.add_id_f32,
                                         64u, div_ceil_u32(ne0, 256u), ne1,
                                         &ka, bufs, 4u, 1, ne2);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_DSV4_MOE_WSUM: {
            const struct ggml_tensor * x = op->src[0];
            const struct ggml_tensor * w = op->src[1];
            uint64_t vax = 0, vaw = 0, vad = 0;
            kiln_gpu_buffer * box = nullptr, * bow = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(x,  vax, box) ||
                !resolve_tensor_va(w,  vaw, bow) ||
                !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t ne     = static_cast<uint32_t>(x->ne[0]);
            const uint32_t n_used = static_cast<uint32_t>(x->ne[1]);
            const uint32_t T      = static_cast<uint32_t>(x->ne[2]);
            if (ne == 0 || n_used == 0 || T == 0) return GGML_STATUS_SUCCESS;
            ggml_kiln::ka_dsv4_moe_wsum_t ka = {};
            ka.x_va    = vax;
            ka.w_va    = vaw;
            ka.dst_va  = vad;
            ka.ne      = ne;
            ka.n_used  = n_used;
            ka.x_nb1   = static_cast<uint32_t>(x->nb[1]);
            ka.x_nb2   = static_cast<uint32_t>(x->nb[2]);
            ka.w_nb1   = n_used * static_cast<uint32_t>(sizeof(float));
            ka.dst_nb1 = static_cast<uint32_t>(op->nb[1]);
            kiln_gpu_buffer * bufs[3] = { box, bow, bod };
            int rc = launch_async_locked(state, state->kernels.dsv4_moe_wsum_f32,
                                         64u, div_ceil_u32(ne, 256u), T, &ka, bufs, 3u, 1);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_FILL: {
            uint64_t vad = 0;
            kiln_gpu_buffer * bod = nullptr;
            if (!resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t n = static_cast<uint32_t>(ggml_nelements(op));
            if (n == 0) return GGML_STATUS_SUCCESS;
            const float fval = ggml_get_op_params_f32(op, 0);
            ggml_kiln::ka_fill_t ka = {};
            ka.dst_va = vad;
            ka.n      = n;
            kiln_gpu_buffer * bufs[1] = { bod };
            if (op->type == GGML_TYPE_F32) {
                ka.val = fval;
                int rc = launch_async_locked(state, state->kernels.fill_f32,
                                             256u, div_ceil_u32(n, 1024u), 1u, &ka, bufs, 1u, 1);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            uint32_t u16_bits = (op->type == GGML_TYPE_F16)
                                    ? static_cast<uint32_t>(ggml_fp32_to_fp16(fval))
                                    : static_cast<uint32_t>(ggml_fp32_to_bf16(fval).bits);
            std::memcpy(&ka.val, &u16_bits, sizeof(uint32_t));
            int rc = launch_async_locked(state, state->kernels.fill_b16,
                                         256u, div_ceil_u32(n, 256u), 1u, &ka, bufs, 1u, 1);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_ARANGE: {
            uint64_t vad = 0;
            kiln_gpu_buffer * bod = nullptr;
            if (!resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t n = static_cast<uint32_t>(ggml_nelements(op));
            if (n == 0) return GGML_STATUS_SUCCESS;
            ggml_kiln::ka_arange_t ka = {};
            ka.dst_va = vad;
            ka.n      = n;
            ka.start  = ggml_get_op_params_f32(op, 0);
            ka.step   = ggml_get_op_params_f32(op, 2);
            kiln_gpu_buffer * bufs[1] = { bod };
            int rc = launch_async_locked(state, state->kernels.arange_f32,
                                         64u, div_ceil_u32(n, 64u), 1u, &ka, bufs, 1u, 1);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_GATED_DELTA_NET: {
            const struct ggml_tensor * q    = op->src[0];
            const struct ggml_tensor * k    = op->src[1];
            const struct ggml_tensor * v    = op->src[2];
            const struct ggml_tensor * g    = op->src[3];
            const struct ggml_tensor * beta = op->src[4];
            const struct ggml_tensor * st   = op->src[5];
            uint64_t vaq = 0, vak = 0, vav = 0, vag = 0, vab = 0, vas = 0, vad = 0;
            kiln_gpu_buffer * boq = nullptr, * bok = nullptr, * bov = nullptr;
            kiln_gpu_buffer * bog = nullptr, * bob = nullptr, * bos = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(q,    vaq, boq) || !resolve_tensor_va(k,    vak, bok) ||
                !resolve_tensor_va(v,    vav, bov) || !resolve_tensor_va(g,    vag, bog) ||
                !resolve_tensor_va(beta, vab, bob) || !resolve_tensor_va(st,   vas, bos) ||
                !resolve_tensor_va(op,   vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t S_v = static_cast<uint32_t>(v->ne[0]);
            const uint32_t H   = static_cast<uint32_t>(v->ne[1]);
            const uint32_t T   = static_cast<uint32_t>(v->ne[2]);
            const uint32_t B   = static_cast<uint32_t>(v->ne[3]);
            if (S_v == 0 || H == 0 || T == 0 || B == 0) return GGML_STATUS_SUCCESS;
            const uint32_t K = static_cast<uint32_t>(ggml_get_op_params_i32(op, 0));
            const uint64_t attn_bytes = static_cast<uint64_t>(S_v) * H * T * B * sizeof(float);
            const uint64_t snap_bytes = static_cast<uint64_t>(S_v) * S_v * H * B * sizeof(float);
            const bool has_replay     = (op->src[6] != nullptr);
            const bool keep_committed = has_replay && (ggml_get_op_params_i32(op, 2) != 0);

            if (has_replay) {
                const struct ggml_tensor * pk    = op->src[6];
                const struct ggml_tensor * pv    = op->src[7];
                const struct ggml_tensor * pgb   = op->src[8];
                const struct ggml_tensor * n_rep = op->src[9];
                uint64_t vapk = 0, vapv = 0, vapgb = 0, vanr = 0;
                kiln_gpu_buffer * bopk = nullptr, * bopv = nullptr, * bopgb = nullptr, * bonr = nullptr;
                if (!resolve_tensor_va(pk, vapk, bopk) || !resolve_tensor_va(pv, vapv, bopv) ||
                    !resolve_tensor_va(pgb, vapgb, bopgb) || !resolve_tensor_va(n_rep, vanr, bonr)) {
                    return GGML_STATUS_FAILED;
                }
                const int64_t n_pend = ggml_get_op_params_i32(op, 1);
                ggml_kiln::ka_gated_delta_net_t rka = {};
                rka.q_va               = vanr;
                rka.k_va               = vapk;
                rka.v_va               = vapv;
                rka.g_va               = vapgb;
                rka.beta_va            = vapgb + static_cast<uint64_t>(n_pend) * pgb->nb[2];
                rka.state_va           = vas;
                rka.dst_va             = vad;
                rka.s_out_va           = vad + attn_bytes;
                rka.S_v                = S_v;
                rka.H                  = H;
                rka.H_k                = static_cast<uint32_t>(pk->ne[1]);
                rka.T                  = 0u;
                rka.B                  = B;
                rka.rq3                = 1u;
                rka.rk3                = 1u;
                rka.flags              = ((g->ne[0] == static_cast<int64_t>(S_v)) ? 1u : 0u) | 2u;
                rka.scale              = 1.0f / std::sqrt(static_cast<float>(S_v));
                rka.K                  = 1u;
                rka.s_seq_stride_bytes = static_cast<uint32_t>(st->nb[3]);
                rka.k_nb1              = static_cast<uint32_t>(pk->nb[1]);
                rka.k_nb2              = static_cast<uint32_t>(pk->nb[2]);
                rka.k_nb3              = static_cast<uint32_t>(pk->nb[3]);
                rka.v_nb1              = static_cast<uint32_t>(pv->nb[1]);
                rka.v_nb2              = static_cast<uint32_t>(pv->nb[2]);
                rka.v_nb3              = static_cast<uint32_t>(pv->nb[3]);
                rka.g_nb1              = static_cast<uint32_t>(pgb->nb[1]);
                rka.g_nb2              = static_cast<uint32_t>(pgb->nb[2]);
                rka.g_nb3              = static_cast<uint32_t>(pgb->nb[3]);
                rka.b_nb1              = static_cast<uint32_t>(pgb->nb[1]);
                rka.b_nb2              = static_cast<uint32_t>(pgb->nb[2]);
                rka.b_nb3              = static_cast<uint32_t>(pgb->nb[3]);
                kiln_gpu_buffer * rbufs[6] = { bonr, bopk, bopv, bopgb, bos, bod };
                int rrc = launch_async_locked(state, state->kernels.gated_delta_net_f32,
                                              128u, H, B, &rka, rbufs, 6u, 4, div_ceil_u32(S_v, 4u));
                if (rrc != 0) return GGML_STATUS_FAILED;
            }

            ggml_kiln::ka_gated_delta_net_t ka = {};
            ka.q_va               = vaq;
            ka.k_va               = vak;
            ka.v_va               = vav;
            ka.g_va               = vag;
            ka.beta_va            = vab;
            ka.state_va           = has_replay ? (vad + attn_bytes) : vas;
            ka.dst_va             = vad;
            ka.s_out_va           = vad + attn_bytes;
            ka.S_v                = S_v;
            ka.H                  = H;
            ka.H_k                = static_cast<uint32_t>(q->ne[1]);
            ka.T                  = T;
            ka.B                  = B;
            ka.rq3                = static_cast<uint32_t>(v->ne[3] / q->ne[3]);
            ka.rk3                = static_cast<uint32_t>(v->ne[3] / k->ne[3]);
            ka.flags              = ((g->ne[0] == static_cast<int64_t>(S_v)) ? 1u : 0u) | (keep_committed ? 4u : 0u);
            ka.scale              = 1.0f / std::sqrt(static_cast<float>(S_v));
            ka.K                  = K;
            ka.s_seq_stride_bytes = has_replay ? (H * S_v * S_v * static_cast<uint32_t>(sizeof(float)))
                                               : static_cast<uint32_t>(st->nb[3]);
            ka.s_snap_lo          = static_cast<uint32_t>(snap_bytes & 0xffffffffull);
            ka.s_snap_hi          = static_cast<uint32_t>(snap_bytes >> 32);
            ka.q_nb1              = static_cast<uint32_t>(q->nb[1]);
            ka.q_nb2              = static_cast<uint32_t>(q->nb[2]);
            ka.q_nb3              = static_cast<uint32_t>(q->nb[3]);
            ka.k_nb1              = static_cast<uint32_t>(k->nb[1]);
            ka.k_nb2              = static_cast<uint32_t>(k->nb[2]);
            ka.k_nb3              = static_cast<uint32_t>(k->nb[3]);
            ka.v_nb1              = static_cast<uint32_t>(v->nb[1]);
            ka.v_nb2              = static_cast<uint32_t>(v->nb[2]);
            ka.v_nb3              = static_cast<uint32_t>(v->nb[3]);
            ka.g_nb1              = static_cast<uint32_t>(g->nb[1]);
            ka.g_nb2              = static_cast<uint32_t>(g->nb[2]);
            ka.g_nb3              = static_cast<uint32_t>(g->nb[3]);
            ka.b_nb1              = static_cast<uint32_t>(beta->nb[1]);
            ka.b_nb2              = static_cast<uint32_t>(beta->nb[2]);
            ka.b_nb3              = static_cast<uint32_t>(beta->nb[3]);
            kiln_gpu_buffer * bufs[7] = { boq, bok, bov, bog, bob, has_replay ? bod : bos, bod };
            int rc = launch_async_locked(state, state->kernels.gated_delta_net_f32,
                                         128u, H, B, &ka, bufs, 7u, has_replay ? 2 : 4, div_ceil_u32(S_v, 4u));
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_DSV4_HC_PRE: {
            const struct ggml_tensor * x = op->src[0];
            const struct ggml_tensor * w = op->src[1];
            uint64_t vax = 0, vaw = 0, vad = 0;
            kiln_gpu_buffer * box = nullptr, * bow = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(x, vax, box) || !resolve_tensor_va(w, vaw, bow) ||
                !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t n_embd   = static_cast<uint32_t>(x->ne[0]);
            const uint32_t hc       = static_cast<uint32_t>(x->ne[1]);
            const uint32_t n_tokens = static_cast<uint32_t>(x->ne[2]);
            if (n_embd == 0 || hc == 0 || n_tokens == 0) return GGML_STATUS_SUCCESS;

            ggml_kiln::ka_dsv4_hc_pre_t ka = {};
            ka.x_va   = vax;
            ka.w_va   = vaw;
            ka.dst_va = vad;
            ka.n_embd = n_embd;
            ka.hc     = hc;
            ka.gated  = ggml_get_op_params_i32(op, 1) != 0 ? 1u : 0u;
            ka.scale  = ggml_get_op_params_f32(op, 0);
            ka.nbx1   = static_cast<uint32_t>(x->nb[1]);
            ka.nbx2   = static_cast<uint32_t>(x->nb[2]);
            ka.nbw0   = static_cast<uint32_t>(w->nb[0]);
            ka.nbw1   = static_cast<uint32_t>(w->nb[1]);
            ka.nbw2   = static_cast<uint32_t>(w->nb[2]);
            ka.nbd1   = static_cast<uint32_t>(op->nb[1]);

            kiln_gpu_buffer * bufs[3] = { box, bow, bod };
            int rc = launch_async_locked(state, state->kernels.dsv4_hc_pre_f32,
                                         64u, div_ceil_u32(n_embd, 64u), n_tokens, &ka, bufs, 3u, 1);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_DSV4_HC_POST: {
            const struct ggml_tensor * x = op->src[0];
            const struct ggml_tensor * r = op->src[1];
            const struct ggml_tensor * p = op->src[2];
            const struct ggml_tensor * c = op->src[3];
            uint64_t vax = 0, var = 0, vap = 0, vac = 0, vad = 0;
            kiln_gpu_buffer * box = nullptr, * bor = nullptr, * bop = nullptr, * boc = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(x, vax, box) || !resolve_tensor_va(r, var, bor) ||
                !resolve_tensor_va(p, vap, bop) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            if (c && !resolve_tensor_va(c, vac, boc)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t n_embd   = static_cast<uint32_t>(x->ne[0]);
            const uint32_t hc       = static_cast<uint32_t>(r->ne[1]);
            const uint32_t n_tokens = static_cast<uint32_t>(x->ne[1]);
            if (n_embd == 0 || hc == 0 || n_tokens == 0) return GGML_STATUS_SUCCESS;

            ggml_kiln::ka_dsv4_hc_post_t ka = {};
            ka.x_va   = vax;
            ka.r_va   = var;
            ka.p_va   = vap;
            ka.c_va   = vac;
            ka.dst_va = vad;
            ka.n_embd = n_embd;
            ka.hc     = hc;
            ka.nbx1   = static_cast<uint32_t>(x->nb[1]);
            ka.nbr1   = static_cast<uint32_t>(r->nb[1]);
            ka.nbr2   = static_cast<uint32_t>(r->nb[2]);
            ka.nbp0   = static_cast<uint32_t>(p->nb[0]);
            ka.nbp1   = static_cast<uint32_t>(p->nb[1]);
            if (c) {
                ka.nbc0 = static_cast<uint32_t>(c->nb[0]);
                ka.nbc1 = static_cast<uint32_t>(c->nb[1]);
                ka.nbc2 = static_cast<uint32_t>(c->nb[2]);
            }
            ka.nbd1   = static_cast<uint32_t>(op->nb[1]);
            ka.nbd2   = static_cast<uint32_t>(op->nb[2]);

            kiln_gpu_buffer * bufs[5] = { box, bor, bop, bod, boc };
            int rc = launch_async_locked(state, state->kernels.dsv4_hc_post_f32,
                                         64u, div_ceil_u32(n_embd, 64u), hc, &ka, bufs, c ? 5u : 4u, 1, n_tokens);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_LIGHTNING_INDEXER: {
            const struct ggml_tensor * q = op->src[0];
            const struct ggml_tensor * k = op->src[1];
            const struct ggml_tensor * w = op->src[2];
            const struct ggml_tensor * m = op->src[3];
            uint64_t vaq = 0, vak = 0, vaw = 0, vam = 0, vad = 0;
            kiln_gpu_buffer * boq = nullptr, * bok = nullptr, * bow = nullptr, * bom = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(q, vaq, boq) || !resolve_tensor_va(k, vak, bok) ||
                !resolve_tensor_va(w, vaw, bow) || !resolve_tensor_va(m, vam, bom) ||
                !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t n_embd   = static_cast<uint32_t>(q->ne[0]);
            const uint32_t n_head   = static_cast<uint32_t>(q->ne[1]);
            const uint32_t n_tokens = static_cast<uint32_t>(q->ne[2]);
            const uint32_t n_stream = static_cast<uint32_t>(q->ne[3]);
            const uint32_t n_kv     = static_cast<uint32_t>(k->ne[2]);
            if (n_embd == 0 || n_head == 0 || n_tokens == 0 || n_stream == 0 || n_kv == 0) {
                return GGML_STATUS_SUCCESS;
            }

            ggml_kiln::ka_lightning_indexer_t ka = {};
            ka.q_va     = vaq;
            ka.k_va     = vak;
            ka.w_va     = vaw;
            ka.m_va     = vam;
            ka.dst_va   = vad;
            ka.n_embd   = n_embd;
            ka.n_head   = n_head;
            ka.k_is_f16 = (k->type == GGML_TYPE_F16) ? 1u : 0u;
            ka.nem3     = static_cast<uint32_t>(m->ne[3]);
            ka.nbq1     = static_cast<uint32_t>(q->nb[1]);
            ka.nbq2     = static_cast<uint32_t>(q->nb[2]);
            ka.nbq3     = static_cast<uint32_t>(q->nb[3]);
            ka.nbk2     = static_cast<uint32_t>(k->nb[2]);
            ka.nbk3     = static_cast<uint32_t>(k->nb[3]);
            ka.nbw1     = static_cast<uint32_t>(w->nb[1]);
            ka.nbw3     = static_cast<uint32_t>(w->nb[3]);
            ka.nbm1     = static_cast<uint32_t>(m->nb[1]);
            ka.nbm3     = static_cast<uint32_t>(m->nb[3]);
            ka.nbd1     = static_cast<uint32_t>(op->nb[1]);
            ka.nbd3     = static_cast<uint32_t>(op->nb[3]);

            kiln_gpu_buffer * bufs[5] = { boq, bok, bow, bom, bod };
            int rc = launch_async_locked(state, state->kernels.lightning_indexer_f32,
                                         32u, n_kv, n_tokens, &ka, bufs, 5u, 1, n_stream);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_TOP_K_MASK: {
            const struct ggml_tensor * mask   = op->src[0];
            const struct ggml_tensor * top_k  = op->src[1];
            const struct ggml_tensor * score  = op->src[2];
            const struct ggml_tensor * blocks = op->src[3];
            const struct ggml_tensor * extra  = op->src[4];

            uint64_t vam = 0, vat = 0, vas = 0, vab = 0, vae = 0, vad = 0;
            kiln_gpu_buffer * bom = nullptr, * bot = nullptr, * bos = nullptr;
            kiln_gpu_buffer * bob = nullptr, * boe = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(mask,  vam, bom) ||
                !resolve_tensor_va(top_k, vat, bot) ||
                !resolve_tensor_va(op,    vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            if (score  && !resolve_tensor_va(score,  vas, bos)) return GGML_STATUS_FAILED;
            if (blocks && !resolve_tensor_va(blocks, vab, bob)) return GGML_STATUS_FAILED;
            if (extra  && !resolve_tensor_va(extra,  vae, boe)) return GGML_STATUS_FAILED;

            const uint32_t n_total = static_cast<uint32_t>(ggml_nelements(op));
            const uint32_t ne1     = static_cast<uint32_t>(op->ne[1]);
            const uint32_t ne2     = static_cast<uint32_t>(op->ne[2]);
            const uint32_t ne3     = static_cast<uint32_t>(op->ne[3]);
            if (n_total == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) {
                return GGML_STATUS_SUCCESS;
            }

            ggml_kiln::ka_fill_t ka_fill = {};
            ka_fill.dst_va = vad;
            ka_fill.n      = n_total;
            kiln_gpu_buffer * fill_bufs[1] = { bod };
            int rc = 0;
            if (op->type == GGML_TYPE_F32) {
                ka_fill.val = -INFINITY;
                rc = launch_async_locked(state, state->kernels.fill_f32,
                                         256u, div_ceil_u32(n_total, 1024u), 1u,
                                         &ka_fill, fill_bufs, 1u, 1);
            } else {
                uint32_t u16_bits = static_cast<uint32_t>(ggml_fp32_to_fp16(-INFINITY));
                std::memcpy(&ka_fill.val, &u16_bits, sizeof(uint32_t));
                rc = launch_async_locked(state, state->kernels.fill_b16,
                                         256u, div_ceil_u32(n_total, 256u), 1u,
                                         &ka_fill, fill_bufs, 1u, 1);
            }
            if (rc != 0) return GGML_STATUS_FAILED;

            ggml_kiln::ka_top_k_mask_t ka = {};
            ka.mask_va   = vam;
            ka.top_k_va  = vat;
            ka.score_va  = vas;
            ka.blocks_va = vab;
            ka.extra_va  = vae;
            ka.dst_va    = vad;
            ka.n_kv      = static_cast<uint32_t>(mask->ne[0]);
            ka.n_top     = static_cast<uint32_t>(top_k->ne[0]);
            ka.n_blk     = blocks ? static_cast<uint32_t>(blocks->ne[0]) : 1u;
            ka.n_pick    = blocks ? static_cast<uint32_t>(blocks->ne[1]) :
                           (score ? static_cast<uint32_t>(score->ne[0]) : static_cast<uint32_t>(mask->ne[0]));
            ka.n_extra   = extra  ? static_cast<uint32_t>(extra->ne[0])  : 0u;
            ka.is_f16    = (op->type == GGML_TYPE_F16) ? 1u : 0u;
            ka.nbm1      = (mask->ne[1] == 1) ? 0u : static_cast<uint32_t>(mask->nb[1]);
            ka.nbm2      = (mask->ne[2] == 1) ? 0u : static_cast<uint32_t>(mask->nb[2]);
            ka.nbm3      = (mask->ne[3] == 1) ? 0u : static_cast<uint32_t>(mask->nb[3]);
            ka.nbt0      = static_cast<uint32_t>(top_k->nb[0]);
            ka.nbt1      = static_cast<uint32_t>(top_k->nb[1]);
            ka.nbt2      = static_cast<uint32_t>(top_k->nb[2]);
            ka.nbt3      = static_cast<uint32_t>(top_k->nb[3]);
            if (score) {
                ka.nbs0 = static_cast<uint32_t>(score->nb[0]);
                ka.nbs1 = static_cast<uint32_t>(score->nb[1]);
                ka.nbs2 = static_cast<uint32_t>(score->nb[2]);
                ka.nbs3 = static_cast<uint32_t>(score->nb[3]);
            }
            if (blocks) {
                ka.nbb0 = static_cast<uint32_t>(blocks->nb[0]);
                ka.nbb1 = static_cast<uint32_t>(blocks->nb[1]);
            }
            if (extra) {
                ka.nbe0 = static_cast<uint32_t>(extra->nb[0]);
                ka.nbe1 = static_cast<uint32_t>(extra->nb[1]);
                ka.nbe2 = static_cast<uint32_t>(extra->nb[2]);
                ka.nbe3 = static_cast<uint32_t>(extra->nb[3]);
            }
            ka.nbd1 = static_cast<uint32_t>(op->nb[1]);
            ka.nbd2 = static_cast<uint32_t>(op->nb[2]);
            ka.nbd3 = static_cast<uint32_t>(op->nb[3]);

            kiln_gpu_buffer * bufs[6] = { bom, bot, bos, bob, boe, bod };
            rc = launch_async_locked(state, state->kernels.top_k_mask_scatter,
                                     256u, ne1, ne2, &ka, bufs, 6u, 2, ne3);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t nrows   = static_cast<uint32_t>(ggml_nrows(src0));
            const uint32_t src_ne0 = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t dst_ne0 = static_cast<uint32_t>(op->ne[0]);
            if (nrows == 0 || src_ne0 == 0 || dst_ne0 == 0) return GGML_STATUS_SUCCESS;
            uint32_t pad_n = 2u;
            while (pad_n < src_ne0) pad_n <<= 1u;
            const uint32_t desc = (op->op == GGML_OP_TOP_K)
                ? 1u
                : (ggml_get_op_params_i32(op, 0) == GGML_SORT_ORDER_DESC ? 1u : 0u);
            ggml_kiln::ka_argsort_t ka = {};
            ka.src_va  = va0;
            ka.dst_va  = vad;
            ka.src_ne0 = src_ne0;
            ka.dst_ne0 = dst_ne0;
            ka.pad_n   = pad_n;
            ka.nb01    = static_cast<uint32_t>(src0->nb[1]);
            ka.nb1     = static_cast<uint32_t>(op->nb[1]);
            ka.desc    = desc;
            kiln_gpu_buffer * bufs[2] = { bo0, bod };
            int rc = launch_async_locked(state, state->kernels.argsort_f32,
                                         512u, nrows, 1u, &ka, bufs, 2u, 1);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_KDA_CONV: {
            const struct ggml_tensor * st = op->src[0];
            uint64_t vast = 0, vad = 0;
            kiln_gpu_buffer * bost = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(st, vast, bost) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t d_conv    = static_cast<uint32_t>(op->src[4]->ne[0]);
            const uint32_t d_inner   = static_cast<uint32_t>(op->src[4]->ne[1]);
            const uint32_t n_seqs    = static_cast<uint32_t>(st->ne[1]);
            const uint32_t n_tok     = static_cast<uint32_t>(op->src[1]->ne[1]);
            const uint32_t n_t       = n_tok / n_seqs;
            const uint32_t n_snap    = static_cast<uint32_t>(ggml_get_op_params_i32(op, 0));
            const uint32_t n_streams = (ggml_get_op_params_i32(op, 1) == 1) ? 1u : 3u;
            const uint32_t st_stride = static_cast<uint32_t>(st->nb[1] / sizeof(float));
            const uint32_t n_r       = static_cast<uint32_t>(st->ne[0]);
            const uint64_t cs_bytes  = static_cast<uint64_t>(d_conv - 1u) * d_inner * sizeof(float);
            const uint64_t y_stride  = static_cast<uint64_t>(d_inner) * n_tok * sizeof(float);
            const uint64_t snew_base = vad + static_cast<uint64_t>(n_streams) * y_stride;
            const uint64_t snap_base = snew_base + static_cast<uint64_t>(n_r) * n_seqs * sizeof(float);

            int barrier = 1;
            for (uint32_t qkv = 0; qkv < n_streams; ++qkv) {
                uint64_t vax = 0, vaw = 0;
                kiln_gpu_buffer * box = nullptr, * bow = nullptr;
                if (!resolve_tensor_va(op->src[1 + qkv], vax, box) ||
                    !resolve_tensor_va(op->src[4 + qkv], vaw, bow)) {
                    return GGML_STATUS_FAILED;
                }
                ggml_kiln::ka_kda_conv_t ka = {};
                ka.state_va  = vast + qkv * cs_bytes;
                ka.x_va      = vax;
                ka.w_va      = vaw;
                ka.y_va      = vad + qkv * y_stride;
                ka.snew_va   = snew_base + qkv * cs_bytes;
                ka.snap_va   = snap_base + qkv * cs_bytes;
                ka.d_conv    = d_conv;
                ka.d_inner   = d_inner;
                ka.n_t       = n_t;
                ka.n_snap    = n_snap;
                ka.st_stride = st_stride;
                ka.n_r       = n_r;
                kiln_gpu_buffer * bufs[4] = { bost, box, bow, bod };
                int rc = launch_async_locked(state, state->kernels.kda_conv_f32,
                                             64u, div_ceil_u32(d_inner, 64u), n_seqs,
                                             &ka, bufs, 4u, barrier ? 2 : 0);
                if (rc != 0) return GGML_STATUS_FAILED;
                barrier = 0;
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_KDA_STEP: {
            const struct ggml_tensor * s    = op->src[0];
            const struct ggml_tensor * q    = op->src[1];
            const struct ggml_tensor * k    = op->src[2];
            const struct ggml_tensor * v    = op->src[3];
            const struct ggml_tensor * gk   = op->src[4];
            const struct ggml_tensor * beta = op->src[5];
            const float eps         = ggml_get_op_params_f32(op, 0);
            const float scale       = ggml_get_op_params_f32(op, 1);
            const float lower_bound = ggml_get_op_params_f32(op, 2);
            const float gated_f     = ggml_get_op_params_f32(op, 3);
            const int32_t op_flags  = ggml_get_op_params_i32(op, 4);
            const bool gated        = (gated_f != 0.0f);

            uint64_t vas = 0, vaq = 0, vak = 0, vav = 0, vag = 0, vab = 0, vadt = 0, vaap = 0, vad = 0;
            kiln_gpu_buffer * bos = nullptr, * boq = nullptr, * bok = nullptr, * bov = nullptr;
            kiln_gpu_buffer * bog = nullptr, * bob = nullptr, * bodt = nullptr, * boap = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(s,    vas, bos) || !resolve_tensor_va(q,    vaq, boq) ||
                !resolve_tensor_va(k,    vak, bok) || !resolve_tensor_va(v,    vav, bov) ||
                !resolve_tensor_va(gk,   vag, bog) || !resolve_tensor_va(beta, vab, bob) ||
                !resolve_tensor_va(op,   vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            if (gated) {
                if (!resolve_tensor_va(op->src[6], vadt, bodt) ||
                    !resolve_tensor_va(op->src[7], vaap, boap)) {
                    return GGML_STATUS_FAILED;
                }
            }
            const uint32_t S_v = static_cast<uint32_t>(s->ne[0]);
            const uint32_t S_k = static_cast<uint32_t>(s->ne[1]);
            const uint32_t H   = static_cast<uint32_t>(s->ne[2]);
            const uint32_t B   = static_cast<uint32_t>(s->ne[3]);
            const uint32_t T   = static_cast<uint32_t>(q->ne[2]);
            if (S_v == 0 || S_k == 0 || H == 0 || B == 0 || T == 0) return GGML_STATUS_SUCCESS;

            uint32_t stype = 0u;
            if (s->type == GGML_TYPE_F16) stype = 1u;
            else if (s->type == GGML_TYPE_BF16) stype = 2u;

            uint32_t flags = (static_cast<uint32_t>(op_flags) & 3u) |
                             (gk->ne[0] == 1 ? 4u : 0u) |
                             (gated ? 8u : 0u);

            ggml_kiln::ka_kda_step_t ka = {};
            ka.s_va          = vas;
            ka.q_va          = vaq;
            ka.k_va          = vak;
            ka.v_va          = vav;
            ka.gk_va         = vag;
            ka.beta_va       = vab;
            ka.dtp_va        = vadt;
            ka.ap_va         = vaap;
            ka.dst_va        = vad;
            ka.S_v           = S_v;
            ka.S_k           = S_k;
            ka.H             = H;
            ka.H_k           = static_cast<uint32_t>(q->ne[1]);
            ka.T             = T;
            ka.s_type        = stype;
            ka.flags         = flags;
            ka.eps           = eps;
            ka.scale         = scale;
            ka.lower_bound   = lower_bound;
            ka.q_nb1         = static_cast<uint32_t>(q->nb[1]);
            ka.q_nb2         = static_cast<uint32_t>(q->nb[2]);
            ka.q_nb3         = static_cast<uint32_t>(q->nb[3]);
            ka.k_nb1         = static_cast<uint32_t>(k->nb[1]);
            ka.k_nb2         = static_cast<uint32_t>(k->nb[2]);
            ka.k_nb3         = static_cast<uint32_t>(k->nb[3]);
            ka.v_nb1         = static_cast<uint32_t>(v->nb[1]);
            ka.v_nb2         = static_cast<uint32_t>(v->nb[2]);
            ka.v_nb3         = static_cast<uint32_t>(v->nb[3]);
            ka.gk_nb1        = static_cast<uint32_t>(gk->nb[1]);
            ka.gk_nb2        = static_cast<uint32_t>(gk->nb[2]);
            ka.gk_nb3        = static_cast<uint32_t>(gk->nb[3]);
            ka.beta_nb0      = static_cast<uint32_t>(beta->nb[0]);
            ka.beta_nb2      = static_cast<uint32_t>(beta->nb[2]);
            ka.beta_nb3      = static_cast<uint32_t>(beta->nb[3]);
            ka.o_total_elems = S_v * H * T * B;

            kiln_gpu_buffer * bufs[9] = { bos, boq, bok, bov, bog, bob, bod, bodt, boap };
            uint32_t nbufs = gated ? 9u : 7u;
            const bool use_reg128 = (state->kernels.kda_step_reg128_f32 >= 0) &&
                                    S_v == 128u && S_k == 128u && stype == 0u &&
                                    !gated && ((flags & 4u) != 0u);
            int rc = use_reg128
                ? launch_async_locked(state, state->kernels.kda_step_reg128_f32,
                                      128u, 4u, H, &ka, bufs, nbufs, 4, B)
                : launch_async_locked(state, state->kernels.kda_step_f32,
                                      128u, H, B, &ka, bufs, nbufs, 1);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_FLASH_ATTN_EXT: {
            const struct ggml_tensor * q     = op->src[0];
            const struct ggml_tensor * k     = op->src[1];
            const struct ggml_tensor * v     = op->src[2];
            const struct ggml_tensor * mask  = op->src[3];
            const struct ggml_tensor * sinks = op->src[4];
            const struct ggml_tensor * bias  = op->src[6];
            const struct ggml_tensor * bidxs = op->src[7];
            uint64_t vaq = 0, vak = 0, vav = 0, vam = 0, vasi = 0, vab = 0, vabi = 0, vad = 0;
            kiln_gpu_buffer * boq = nullptr, * bok = nullptr, * bov = nullptr;
            kiln_gpu_buffer * bom = nullptr, * bosi = nullptr, * bob = nullptr, * bobi = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(q,  vaq, boq) || !resolve_tensor_va(k,  vak, bok) ||
                !resolve_tensor_va(v,  vav, bov) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            if (mask  && !resolve_tensor_va(mask,  vam,  bom))  return GGML_STATUS_FAILED;
            if (sinks && !resolve_tensor_va(sinks, vasi, bosi)) return GGML_STATUS_FAILED;
            if (bias  && !resolve_tensor_va(bias,  vab,  bob))  return GGML_STATUS_FAILED;
            if (bidxs && !resolve_tensor_va(bidxs, vabi, bobi)) return GGML_STATUS_FAILED;

            const uint32_t DK   = static_cast<uint32_t>(k->ne[0]);
            const uint32_t DV   = static_cast<uint32_t>(v->ne[0]);
            const uint32_t N_Q  = static_cast<uint32_t>(q->ne[1]);
            const uint32_t N_KV = static_cast<uint32_t>(k->ne[1]);
            const uint32_t H_Q  = static_cast<uint32_t>(q->ne[2]);
            const uint32_t H_KV = static_cast<uint32_t>(k->ne[2]);
            const uint32_t B    = static_cast<uint32_t>(q->ne[3]);
            if (DK == 0 || DV == 0 || N_Q == 0 || H_Q == 0 || B == 0) return GGML_STATUS_SUCCESS;

            const float scale         = ggml_get_op_params_f32(op, 0);
            const float max_bias      = ggml_get_op_params_f32(op, 1);
            const float logit_softcap = ggml_get_op_params_f32(op, 2);

            const uint32_t n_head_log2 = 1u << static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(H_Q))));
            const float m0 = (max_bias > 0.0f) ? std::pow(2.0f, -max_bias / static_cast<float>(n_head_log2)) : 1.0f;
            const float m1 = (max_bias > 0.0f) ? std::pow(2.0f, -(max_bias * 0.5f) / static_cast<float>(n_head_log2)) : 1.0f;

            uint32_t flags = (k->type == GGML_TYPE_F16 ? 1u : 0u) |
                             (v->type == GGML_TYPE_F16 ? 2u : 0u) |
                             (mask != nullptr ? 4u : 0u) |
                             (sinks != nullptr ? 8u : 0u) |
                             (logit_softcap != 0.0f ? 16u : 0u) |
                             (max_bias > 0.0f ? 32u : 0u) |
                             ((bias != nullptr && bidxs != nullptr) ? 64u : 0u);

            ggml_kiln::ka_flash_attn_t ka = {};
            ka.q_va        = vaq;
            ka.k_va        = vak;
            ka.v_va        = vav;
            ka.mask_va     = vam;
            ka.sinks_va    = vasi;
            ka.dst_va      = vad;
            ka.DK          = DK;
            ka.DV          = DV;
            ka.N_Q         = N_Q;
            ka.N_KV        = N_KV;
            ka.H_Q         = H_Q;
            ka.gqa_ratio   = H_Q / H_KV;
            ka.flags       = flags;
            ka.scale       = scale;
            ka.softcap     = logit_softcap;
            ka.inv_softcap = (logit_softcap != 0.0f) ? (1.0f / logit_softcap) : 0.0f;
            ka.m0          = m0;
            ka.m1          = m1;
            ka.n_head_log2 = n_head_log2;
            ka.q_nb1       = static_cast<uint32_t>(q->nb[1]);
            ka.q_nb2       = static_cast<uint32_t>(q->nb[2]);
            ka.q_nb3       = static_cast<uint32_t>(q->nb[3]);
            ka.k_nb1       = static_cast<uint32_t>(k->nb[1]);
            ka.k_nb2       = static_cast<uint32_t>(k->nb[2]);
            ka.k_nb3       = static_cast<uint32_t>(k->nb[3]);
            ka.v_nb1       = static_cast<uint32_t>(v->nb[1]);
            ka.v_nb2       = static_cast<uint32_t>(v->nb[2]);
            ka.v_nb3       = static_cast<uint32_t>(v->nb[3]);
            ka.m_nb1       = mask ? static_cast<uint32_t>(mask->nb[1]) : 0u;
            ka.m_nb2       = mask ? static_cast<uint32_t>(mask->nb[2]) : 0u;
            ka.m_nb3       = mask ? static_cast<uint32_t>(mask->nb[3]) : 0u;
            ka.m_ne2       = mask ? static_cast<uint32_t>(mask->ne[2]) : 1u;
            ka.m_ne3       = mask ? static_cast<uint32_t>(mask->ne[3]) : 1u;
            ka.dst_nb1     = static_cast<uint32_t>(op->nb[1]);
            ka.dst_nb2     = static_cast<uint32_t>(op->nb[2]);
            ka.dst_nb3     = static_cast<uint32_t>(op->nb[3]);
            ka.sinks_nb0   = sinks ? static_cast<uint32_t>(sinks->nb[0]) : 0u;
            ka.sinks_nb1   = sinks ? static_cast<uint32_t>(sinks->nb[1]) : 0u;
            ka.sinks_ne1   = sinks ? static_cast<uint32_t>(sinks->ne[1]) : 1u;
            ka.bias_va       = vab;
            ka.bias_idxs_va  = vabi;
            ka.bias_n_bins   = bias  ? static_cast<uint32_t>(bias->ne[0])  : 0u;
            ka.bias_nb1      = bias  ? static_cast<uint32_t>(bias->nb[1])  : 0u;
            ka.bias_nb2      = bias  ? static_cast<uint32_t>(bias->nb[2])  : 0u;
            ka.bias_idxs_nb1 = bidxs ? static_cast<uint32_t>(bidxs->nb[1]) : 0u;

            kiln_gpu_buffer * bufs[9] = { boq, bok, bov, bod, bom, bosi, bob, bobi, nullptr };
            uint32_t nbufs = 4u;
            if (bom)  bufs[nbufs++] = bom;
            if (bosi) bufs[nbufs++] = bosi;
            if (bob)  bufs[nbufs++] = bob;
            if (bobi) bufs[nbufs++] = bobi;
            const bool use_fa_w32_128 = ((DK & 3u) == 0u && (DV & 3u) == 0u && DK <= 128u && DV <= 128u);
            const bool use_fa_w32_256 = !use_fa_w32_128 && ((DK & 3u) == 0u && (DV & 3u) == 0u && DK <= 256u && DV <= 256u);

            // Split-K FlashDecoding for decode (N_Q == 1) with long KV (N_KV >= 256):
            // saturates all 40 CUs instead of launching only H_Q wave32s!
            if (N_Q == 1u && N_KV >= 128u && !bias && (use_fa_w32_128 || use_fa_w32_256)) {
                const uint32_t kv_per_split = (N_KV <= 512u) ? 16u
                                            : (N_KV <= 1024u) ? 16u
                                            : ((div_ceil_u32(N_KV, (N_KV >= 8192u) ? 64u : 32u) + 31u) / 32u) * 32u;
                const uint32_t S = div_ceil_u32(N_KV, kv_per_split);
                if (S >= 2u) {
                    const size_t need_bytes = std::max<size_t>(4096u, static_cast<size_t>(B) * H_Q * S * 1040u);
                    if (!state->fa_split_bo || state->fa_split_sz < need_bytes) {
                        ensure_idle_locked(state);
                        clear_captured_graphs_locked(state);
                        if (state->fa_split_bo) {
                            kiln_gpu_buffer_free(state->fa_split_bo);
                            state->fa_split_bo = nullptr;
                            state->fa_split_sz = 0;
                        }
                        if (kiln_gpu_buffer_alloc(state->gpu, need_bytes, KILN_GPU_HEAP_GTT, &state->fa_split_bo) != 0) {
                            return GGML_STATUS_FAILED;
                        }
                        state->fa_split_sz = need_bytes;
                    }
                    const uint64_t vascr = kiln_gpu_buffer_address(state->fa_split_bo);
                    ggml_kiln::ka_flash_attn_t ka1 = ka;
                    ka1.dst_va = vascr;
                    ka1.N_Q    = kv_per_split;
                    ka1.pad0   = S;
                    kiln_gpu_buffer * bufs1[6] = { boq, bok, bov, state->fa_split_bo, bom, bosi };
                    uint32_t nb1 = 4u;
                    if (bom)  bufs1[nb1++] = bom;
                    if (bosi) bufs1[nb1++] = bosi;
                    int rc = launch_async_locked(state, state->kernels.flash_attn_splitk_d256,
                                                 32u, S, H_Q, &ka1, bufs1, nb1, 4, B);
                    if (rc != 0) return GGML_STATUS_FAILED;

                    ggml_kiln::ka_flash_attn_t ka2 = ka;
                    ka2.q_va = vascr;
                    ka2.pad0 = S;
                    kiln_gpu_buffer * bufs2[3] = { state->fa_split_bo, bod, bosi };
                    uint32_t nb2 = bosi ? 3u : 2u;
                    rc = launch_async_locked(state, state->kernels.flash_attn_splitk_reduce,
                                             32u, 1u, H_Q, &ka2, bufs2, nb2, 3, B);
                    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                }
            }

            int rc = use_fa_w32_128
                ? launch_async_locked(state, state->kernels.flash_attn_w32_d128,
                                      32u, N_Q, H_Q, &ka, bufs, nbufs, 4, B)
                : (use_fa_w32_256
                    ? launch_async_locked(state, state->kernels.flash_attn_w32_d256,
                                          32u, N_Q, H_Q, &ka, bufs, nbufs, 4, B)
                    : launch_async_locked(state, state->kernels.flash_attn_ext_f32,
                                          64u, N_Q, H_Q, &ka, bufs, nbufs, 4, B));
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_QTIP_MUL_MAT:
        case GGML_OP_QTIP_MUL_MAT_ID:
            return dispatch_qtip_locked(state, op, nullptr, op);

        case GGML_OP_FLUTE_LUT_MUL_MAT:
        case GGML_OP_FLUTE_LUT_MUL_MAT_ID:
            return dispatch_flute_locked(state, op, nullptr, op);

        case GGML_OP_BITCOS_MUL_MAT:
        case GGML_OP_BITCOS_MUL_MAT_ID:
            return dispatch_bitcos_locked(state, op, nullptr, op);

        case GGML_OP_SPARSE_CSR_MUL_MAT:
        case GGML_OP_SPARSE_CSR_MUL_MAT_ID: {
            const bool is_id = (op->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID);
            const struct ggml_tensor * rp  = op->src[0];
            const struct ggml_tensor * ci  = op->src[1];
            const struct ggml_tensor * val = op->src[2];
            const struct ggml_tensor * x   = op->src[3];
            const struct ggml_tensor * ids = is_id ? op->src[4] : nullptr;

            uint64_t varp = 0, vaci = 0, vacv = 0, vax = 0, vaids = 0, vad = 0;
            kiln_gpu_buffer * borp = nullptr, * boci = nullptr, * bocv = nullptr;
            kiln_gpu_buffer * box = nullptr, * boids = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(rp,  varp, borp) || !resolve_tensor_va(ci,  vaci, boci) ||
                !resolve_tensor_va(val, vacv, bocv) || !resolve_tensor_va(x,   vax,  box)  ||
                !resolve_tensor_va(op,  vad,  bod)) {
                return GGML_STATUS_FAILED;
            }
            if (is_id && !resolve_tensor_va(ids, vaids, boids)) return GGML_STATUS_FAILED;

            const uint32_t d_out  = static_cast<uint32_t>(op->ne[0]);
            const uint32_t n_used = is_id ? static_cast<uint32_t>(op->ne[1]) : 1u;
            const uint32_t n_tok  = is_id ? static_cast<uint32_t>(op->ne[2]) : static_cast<uint32_t>(op->ne[1]);
            if (d_out == 0u || n_used == 0u || n_tok == 0u) return GGML_STATUS_SUCCESS;

            const uint32_t n_expert = is_id ? static_cast<uint32_t>((rp->ne[0] - 1) / d_out) : 1u;
            ggml_kiln::ka_sparse_csr_t ka = {};
            ka.rp_va    = varp;
            ka.ci_va    = vaci;
            ka.cv_va    = vacv;
            ka.x_va     = vax;
            ka.ids_va   = vaids;
            ka.dst_va   = vad;
            ka.d_out    = d_out;
            ka.n_expert = n_expert;
            ka.n_x      = is_id ? static_cast<uint32_t>(x->ne[1]) : 1u;
            ka.flags    = (is_id ? 1u : 0u) | (val->type == GGML_TYPE_F16 ? 2u : 0u);
            ka.x_nb1    = static_cast<uint32_t>(x->nb[1]);
            ka.x_nb2    = is_id ? static_cast<uint32_t>(x->nb[2]) : 0u;
            ka.ids_nb0  = is_id ? static_cast<uint32_t>(ids->nb[0]) : 0u;
            ka.ids_nb1  = is_id ? static_cast<uint32_t>(ids->nb[1]) : 0u;
            ka.dst_nb1  = is_id ? static_cast<uint32_t>(op->nb[1]) : 0u;
            ka.dst_nb2  = is_id ? static_cast<uint32_t>(op->nb[2]) : static_cast<uint32_t>(op->nb[1]);

            kiln_gpu_buffer * bufs[6] = { borp, boci, bocv, box, bod, boids };
            int rc = launch_async_locked(state, state->kernels.sparse_csr_mul_mat,
                                         64u, div_ceil_u32(d_out, 64u), n_used,
                                         &ka, bufs, is_id ? 6u : 5u, 1, n_tok);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_SUPER_EXPERT_ROUTE: {
            const struct ggml_tensor * ids    = op->src[0];
            const struct ggml_tensor * se_ids = op->src[1];
            uint64_t vaids = 0, vase = 0, vad = 0;
            kiln_gpu_buffer * boids = nullptr, * bose = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(ids,    vaids, boids) ||
                !resolve_tensor_va(se_ids, vase,  bose)  ||
                !resolve_tensor_va(op,     vad,   bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t n_used = static_cast<uint32_t>(ids->ne[0]);
            const uint32_t n_tok  = static_cast<uint32_t>(ids->ne[1]);
            const uint32_t n_se   = static_cast<uint32_t>(se_ids->ne[0]);
            const uint32_t mode   = static_cast<uint32_t>(ggml_get_op_params_i32(op, 0));
            if (n_used == 0u || n_tok == 0u) return GGML_STATUS_SUCCESS;
            ggml_kiln::ka_super_expert_route_t ka = {};
            ka.ids_va   = vaids;
            ka.se_va    = vase;
            ka.dst_va   = vad;
            ka.n_used   = n_used;
            ka.n_se     = n_se;
            ka.ids_nb0  = static_cast<uint32_t>(ids->nb[0]);
            ka.ids_nb1  = static_cast<uint32_t>(ids->nb[1]);
            ka.dst_nb_s = (mode == 0u) ? static_cast<uint32_t>(op->nb[0]) : static_cast<uint32_t>(op->nb[1]);
            ka.dst_nb_t = (mode == 0u) ? static_cast<uint32_t>(op->nb[1]) : static_cast<uint32_t>(op->nb[2]);
            ka.mode     = mode;
            kiln_gpu_buffer * bufs[3] = { boids, bose, bod };
            int rc = launch_async_locked(state, state->kernels.super_expert_route,
                                         64u, div_ceil_u32(n_used, 64u), n_tok,
                                         &ka, bufs, 3u, 1);
            return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        case GGML_OP_CUMSUM: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            const uint32_t ne3 = static_cast<uint32_t>(op->ne[3]);
            if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) return GGML_STATUS_SUCCESS;
            kiln_gpu_buffer * bufs[2] = { bo0, bod };
            if (ne2 <= 65535u && ne3 <= 65535u &&
                fits_u32_size(src0->nb[2]) && fits_u32_size(src0->nb[3]) &&
                fits_u32_size(op->nb[2])   && fits_u32_size(op->nb[3])) {
                ggml_kiln::ka_cumsum_t ka = {};
                ka.src_va = va0;
                ka.dst_va = vad;
                ka.ne0    = ne0;
                ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                ka.nb03   = static_cast<uint32_t>(src0->nb[3]);
                ka.nb2    = static_cast<uint32_t>(op->nb[2]);
                ka.nb3    = static_cast<uint32_t>(op->nb[3]);
                int rc = launch_async_locked(state, state->kernels.cumsum_f32, 64u, ne1, ne2, &ka, bufs, 2u, 1, ne3);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                    ggml_kiln::ka_cumsum_t ka = {};
                    ka.src_va = va0 + static_cast<uint64_t>(i2) * src0->nb[2] + static_cast<uint64_t>(i3) * src0->nb[3];
                    ka.dst_va = vad + static_cast<uint64_t>(i2) * op->nb[2]   + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0    = ne0;
                    ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                    int rc = launch_async_locked(state, state->kernels.cumsum_f32, 64u, ne1, 1u, &ka, bufs, 2u, barrier);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_TRI: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(op->ne[1]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            const uint32_t ne3 = static_cast<uint32_t>(op->ne[3]);
            const uint32_t ttype = static_cast<uint32_t>(ggml_get_op_params_i32(op, 0));
            if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) return GGML_STATUS_SUCCESS;
            kiln_gpu_buffer * bufs[2] = { bo0, bod };
            if ((static_cast<uint64_t>(ne2) * ne3 <= 65535u) &&
                fits_u32_size(src0->nb[2]) && fits_u32_size(src0->nb[3]) &&
                fits_u32_size(op->nb[2])   && fits_u32_size(op->nb[3])) {
                ggml_kiln::ka_tri_t ka = {};
                ka.src_va = va0;
                ka.dst_va = vad;
                ka.ne0    = ne0;
                ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                ka.ttype  = ttype;
                ka.ne2    = (ne3 > 1u) ? ne2 : 0u;
                ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                ka.nb03   = static_cast<uint32_t>(src0->nb[3]);
                ka.nb2    = static_cast<uint32_t>(op->nb[2]);
                ka.nb3    = static_cast<uint32_t>(op->nb[3]);
                int rc = launch_async_locked(state, state->kernels.tri_f32, 64u, div_ceil_u32(ne0, 64u), ne1, &ka, bufs, 2u, 1, ne2 * ne3);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                    ggml_kiln::ka_tri_t ka = {};
                    ka.src_va = va0 + static_cast<uint64_t>(i2) * src0->nb[2] + static_cast<uint64_t>(i3) * src0->nb[3];
                    ka.dst_va = vad + static_cast<uint64_t>(i2) * op->nb[2]   + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0    = ne0;
                    ka.nb01   = static_cast<uint32_t>(src0->nb[1]);
                    ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                    ka.ttype  = ttype;
                    int rc = launch_async_locked(state, state->kernels.tri_f32, 64u, div_ceil_u32(ne0, 64u), ne1, &ka, bufs, 2u, barrier);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_DIAG: {
            const struct ggml_tensor * src0 = op->src[0];
            uint64_t va0 = 0, vad = 0;
            kiln_gpu_buffer * bo0 = nullptr, * bod = nullptr;
            if (!resolve_tensor_va(src0, va0, bo0) || !resolve_tensor_va(op, vad, bod)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t ne0 = static_cast<uint32_t>(op->ne[0]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            const uint32_t ne3 = static_cast<uint32_t>(op->ne[3]);
            if (ne0 == 0 || ne2 == 0 || ne3 == 0) return GGML_STATUS_SUCCESS;
            kiln_gpu_buffer * bufs[2] = { bo0, bod };
            if ((static_cast<uint64_t>(ne2) * ne3 <= 65535u) &&
                fits_u32_size(src0->nb[2]) && fits_u32_size(src0->nb[3]) &&
                fits_u32_size(op->nb[2])   && fits_u32_size(op->nb[3])) {
                ggml_kiln::ka_diag_t ka = {};
                ka.src_va = va0;
                ka.dst_va = vad;
                ka.ne0    = ne0;
                ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                ka.ne2    = (ne3 > 1u) ? ne2 : 0u;
                ka.nb02   = static_cast<uint32_t>(src0->nb[2]);
                ka.nb03   = static_cast<uint32_t>(src0->nb[3]);
                ka.nb2    = static_cast<uint32_t>(op->nb[2]);
                ka.nb3    = static_cast<uint32_t>(op->nb[3]);
                int rc = launch_async_locked(state, state->kernels.diag_f32, 64u, div_ceil_u32(ne0, 64u), ne0, &ka, bufs, 2u, 1, ne2 * ne3);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            int barrier = 1;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                for (int64_t i2 = 0; i2 < op->ne[2]; ++i2) {
                    ggml_kiln::ka_diag_t ka = {};
                    ka.src_va = va0 + static_cast<uint64_t>(i2) * src0->nb[2] + static_cast<uint64_t>(i3) * src0->nb[3];
                    ka.dst_va = vad + static_cast<uint64_t>(i2) * op->nb[2]   + static_cast<uint64_t>(i3) * op->nb[3];
                    ka.ne0    = ne0;
                    ka.nb1    = static_cast<uint32_t>(op->nb[1]);
                    int rc = launch_async_locked(state, state->kernels.diag_f32, 64u, div_ceil_u32(ne0, 64u), ne0, &ka, bufs, 2u, barrier);
                    if (rc != 0) return GGML_STATUS_FAILED;
                    barrier = 0;
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        case GGML_OP_SOLVE_TRI: {
            const struct ggml_tensor * a = op->src[0];
            const struct ggml_tensor * b = op->src[1];
            uint64_t vaa = 0, vab = 0, vax = 0;
            kiln_gpu_buffer * boa = nullptr, * bob = nullptr, * box = nullptr;
            if (!resolve_tensor_va(a, vaa, boa) || !resolve_tensor_va(b, vab, bob) || !resolve_tensor_va(op, vax, box)) {
                return GGML_STATUS_FAILED;
            }
            const uint32_t n   = static_cast<uint32_t>(a->ne[0]);
            const uint32_t k   = static_cast<uint32_t>(b->ne[0]);
            const uint32_t ne2 = static_cast<uint32_t>(op->ne[2]);
            const uint32_t ne3 = static_cast<uint32_t>(op->ne[3]);
            const uint32_t lower = ggml_get_op_params_i32(op, 0) ? 1u : 0u;
            if (n == 0 || k == 0 || ne2 == 0 || ne3 == 0) return GGML_STATUS_SUCCESS;
            kiln_gpu_buffer * bufs[3] = { boa, bob, box };
            if (ne2 <= 65535u && ne3 <= 65535u &&
                fits_u32_size(a->nb[3]) && fits_u32_size(b->nb[3]) && fits_u32_size(op->nb[3])) {
                ggml_kiln::ka_solve_tri_t ka = {};
                ka.a_va  = vaa;
                ka.b_va  = vab;
                ka.x_va  = vax;
                ka.n     = n;
                ka.k     = k;
                ka.a_nb1 = static_cast<uint32_t>(a->nb[1]);
                ka.a_nb2 = static_cast<uint32_t>(a->nb[2]);
                ka.b_nb1 = static_cast<uint32_t>(b->nb[1]);
                ka.b_nb2 = static_cast<uint32_t>(b->nb[2]);
                ka.x_nb1 = static_cast<uint32_t>(op->nb[1]);
                ka.x_nb2 = static_cast<uint32_t>(op->nb[2]);
                ka.lower = lower;
                ka.a_nb3 = static_cast<uint32_t>(a->nb[3]);
                ka.b_nb3 = static_cast<uint32_t>(b->nb[3]);
                ka.x_nb3 = static_cast<uint32_t>(op->nb[3]);
                int rc = launch_async_locked(state, state->kernels.solve_tri_f32,
                                             64u, div_ceil_u32(k, 64u), ne2,
                                             &ka, bufs, 3u, 4, ne3);
                return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            int barrier = 4;
            for (int64_t i3 = 0; i3 < op->ne[3]; ++i3) {
                ggml_kiln::ka_solve_tri_t ka = {};
                ka.a_va  = vaa + static_cast<uint64_t>(i3) * a->nb[3];
                ka.b_va  = vab + static_cast<uint64_t>(i3) * b->nb[3];
                ka.x_va  = vax + static_cast<uint64_t>(i3) * op->nb[3];
                ka.n     = n;
                ka.k     = k;
                ka.a_nb1 = static_cast<uint32_t>(a->nb[1]);
                ka.a_nb2 = static_cast<uint32_t>(a->nb[2]);
                ka.b_nb1 = static_cast<uint32_t>(b->nb[1]);
                ka.b_nb2 = static_cast<uint32_t>(b->nb[2]);
                ka.x_nb1 = static_cast<uint32_t>(op->nb[1]);
                ka.x_nb2 = static_cast<uint32_t>(op->nb[2]);
                ka.lower = lower;
                int rc = launch_async_locked(state, state->kernels.solve_tri_f32,
                                             64u, div_ceil_u32(k, 64u), ne2,
                                             &ka, bufs, 3u, barrier);
                if (rc != 0) return GGML_STATUS_FAILED;
                barrier = 0;
            }
            return GGML_STATUS_SUCCESS;
        }

        default:
            GGML_LOG_ERROR("KILN: unsupported op %s\n", ggml_op_name(op->op));
            return GGML_STATUS_FAILED;
    }
}

// ============================================================================
// Backend interface
// ============================================================================

static ggml_guid_t ggml_backend_kiln_guid(void) {
    static ggml_guid guid = {
        0x41, 0x4d, 0x44, 0x4f, 0x53, 0x53, 0x2d, 0x47,
        0x50, 0x55, 0x4e, 0x50, 0x55, 0x30, 0x32, 0x30
    };
    return &guid;
}

static const char * ggml_backend_kiln_get_name(ggml_backend_t backend) {
    auto * bctx = static_cast<kiln_backend_context *>(backend->context);
    return bctx->name.c_str();
}

static void ggml_backend_kiln_free(ggml_backend_t backend) {
    auto * bctx = static_cast<kiln_backend_context *>(backend->context);
    if (bctx) {
        ensure_idle(bctx->state);
        delete bctx;
    }
    delete backend;
}

static void ggml_backend_kiln_synchronize(ggml_backend_t backend) {
    auto * bctx = static_cast<kiln_backend_context *>(backend->context);
    ensure_idle(bctx->state);
}

static bool resolve_tensor_va_range(const struct ggml_tensor * t, kiln_va_range & out) {
    uint64_t va = 0;
    kiln_gpu_buffer * bo = nullptr;
    if (!resolve_tensor_va(t, va, bo)) {
        return false;
    }
    uint64_t span = static_cast<uint64_t>(ggml_nbytes(t));
    // Views / transposed / permuted tensors can span beyond ggml_nbytes(t).
    uint64_t extent = static_cast<uint64_t>(ggml_type_size(t->type));
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            const uint64_t step = static_cast<uint64_t>(t->ne[d] - 1) * static_cast<uint64_t>(t->nb[d]);
            extent += step;
        }
    }
    if (extent > span) {
        span = extent;
    }
    if (span == 0u) {
        span = 1u;
    }
    out.lo = va;
    out.hi = va + span;
    return true;
}

static enum ggml_status launch_rope_fused_locked(kiln_device_state * state,
                                                 const struct ggml_tensor * rope_op,
                                                 const struct ggml_tensor * set_rows_op) {
    const struct ggml_tensor * src0    = rope_op->src[0];
    const struct ggml_tensor * pos     = rope_op->src[1];
    const struct ggml_tensor * ff      = rope_op->src[2];
    const struct ggml_tensor * row_ids = set_rows_op->src[1];
    uint64_t va0 = 0, vap = 0, vaf = 0, vad = 0, var = 0;
    kiln_gpu_buffer * bo0 = nullptr, * bop = nullptr, * bof = nullptr, * bod = nullptr, * bor = nullptr;
    if (!resolve_tensor_va(src0,        va0, bo0) ||
        !resolve_tensor_va(pos,         vap, bop) ||
        !resolve_tensor_va(set_rows_op, vad, bod) ||
        !resolve_tensor_va(row_ids,     var, bor)) {
        return GGML_STATUS_FAILED;
    }
    if (ff && !resolve_tensor_va(ff, vaf, bof)) return GGML_STATUS_FAILED;
    const int dst_type = map_set_rows_type(set_rows_op->type);
    if (dst_type < 0) return GGML_STATUS_FAILED;

    const int32_t n_dims     = ggml_get_op_params_i32(rope_op, 1);
    const int32_t mode       = ggml_get_op_params_i32(rope_op, 2);
    const int32_t n_ctx_orig = ggml_get_op_params_i32(rope_op, 4);
    const float freq_base    = ggml_get_op_params_f32(rope_op, 5);
    const float freq_scale   = ggml_get_op_params_f32(rope_op, 6);
    const float ext_factor   = ggml_get_op_params_f32(rope_op, 7);
    const float attn_factor  = ggml_get_op_params_f32(rope_op, 8);
    const float beta_fast    = ggml_get_op_params_f32(rope_op, 9);
    const float beta_slow    = ggml_get_op_params_f32(rope_op, 10);
    int32_t sections[4]      = { 0, 0, 0, 0 };
    std::memcpy(sections, rope_op->op_params + 11, sizeof(sections));
    const int32_t rope_offset = ggml_get_op_params_i32(rope_op, 15);

    float corr_dims[2] = { 0.0f, 0.0f };
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope_op), corr_dims);

    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_dims));
    const float log2_theta_scale = std::log2(theta_scale);
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
    }
    const float corr_inv_span = 1.0f / std::max(0.001f, corr_dims[1] - corr_dims[0]);

    const uint32_t ne0 = static_cast<uint32_t>(rope_op->ne[0]);
    const uint32_t ne1 = static_cast<uint32_t>(rope_op->ne[1]);
    const uint32_t ne2 = static_cast<uint32_t>(rope_op->ne[2]);
    if (ne0 == 0 || ne1 == 0 || ne2 == 0) return GGML_STATUS_SUCCESS;

    ggml_kiln::ka_rope_t ka = {};
    ka.src_va           = va0;
    ka.pos_va           = vap;
    ka.ff_va            = vaf;
    ka.dst_va           = vad;
    ka.ne0              = ne0;
    ka.n_dims           = static_cast<uint32_t>(n_dims);
    ka.nb01             = static_cast<uint32_t>(src0->nb[1]);
    ka.nb02             = static_cast<uint32_t>(src0->nb[2]);
    ka.nb1              = ne0 * static_cast<uint32_t>(ggml_element_size(set_rows_op));
    ka.nb2              = static_cast<uint32_t>(set_rows_op->nb[1]);
    ka.mode             = static_cast<uint32_t>(mode);
    ka.has_ff           = ff ? 1u : 0u;
    ka.log2_theta_scale = log2_theta_scale;
    ka.freq_scale       = freq_scale;
    ka.ext_factor       = ext_factor;
    ka.mscale           = mscale;
    ka.corr_low         = corr_dims[0];
    ka.corr_inv_span    = corr_inv_span;
    ka.ne2              = ne2;
    ka.sec0             = static_cast<uint32_t>(sections[0]);
    ka.sec1             = static_cast<uint32_t>(sections[1]);
    ka.sec2             = static_cast<uint32_t>(sections[2]);
    ka.sec3             = static_cast<uint32_t>(sections[3]);
    ka.row_ids_va       = var;
    ka.row_ids_nb0      = static_cast<uint32_t>(row_ids->nb[0]);
    ka.dst_type         = static_cast<uint32_t>(dst_type);
    ka.pad0             = static_cast<uint32_t>(rope_offset) << 1;

    kiln_gpu_buffer * bufs[5] = { bo0, bop, bof, bod, bor };
    int rc = launch_async_locked(state, state->kernels.rope_f32,
                                 64u, div_ceil_u32(ne0 / 2u, 64u), ne1,
                                 &ka, bufs, 5u, 1, ne2);
    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static enum ggml_status launch_kda_conv_locked(kiln_device_state * state,
                                               struct ggml_tensor * op,
                                               uint64_t s_out_va_override,
                                               kiln_gpu_buffer * s_out_bo_override,
                                               uint32_t s_out_stride_elems) {
    const struct ggml_tensor * st = op->src[0];
    uint64_t vast = 0, vad = 0;
    kiln_gpu_buffer * bost = nullptr, * bod = nullptr;
    if (!resolve_tensor_va(st, vast, bost) || !resolve_tensor_va(op, vad, bod)) {
        return GGML_STATUS_FAILED;
    }
    const uint32_t d_conv    = static_cast<uint32_t>(op->src[4]->ne[0]);
    const uint32_t d_inner   = static_cast<uint32_t>(op->src[4]->ne[1]);
    const uint32_t n_seqs    = static_cast<uint32_t>(st->ne[1]);
    const uint32_t n_tok     = static_cast<uint32_t>(op->src[1]->ne[1]);
    const uint32_t n_t       = n_tok / n_seqs;
    const uint32_t n_snap    = static_cast<uint32_t>(ggml_get_op_params_i32(op, 0));
    const uint32_t n_streams = (ggml_get_op_params_i32(op, 1) == 1) ? 1u : 3u;
    const uint32_t st_stride = static_cast<uint32_t>(st->nb[1] / sizeof(float));
    const uint32_t n_r       = s_out_va_override ? s_out_stride_elems : static_cast<uint32_t>(st->ne[0]);
    const uint64_t cs_bytes  = static_cast<uint64_t>(d_conv - 1u) * d_inner * sizeof(float);
    const uint64_t y_stride  = static_cast<uint64_t>(d_inner) * n_tok * sizeof(float);
    const uint64_t snew_base = s_out_va_override ? s_out_va_override
                                                 : (vad + static_cast<uint64_t>(n_streams) * y_stride);
    const uint64_t snap_base = vad + static_cast<uint64_t>(n_streams) * y_stride +
                               static_cast<uint64_t>(st->ne[0]) * n_seqs * sizeof(float);

    int barrier = 1;
    for (uint32_t qkv = 0; qkv < n_streams; ++qkv) {
        uint64_t vax = 0, vaw = 0;
        kiln_gpu_buffer * box = nullptr, * bow = nullptr;
        if (!resolve_tensor_va(op->src[1 + qkv], vax, box) ||
            !resolve_tensor_va(op->src[4 + qkv], vaw, bow)) {
            return GGML_STATUS_FAILED;
        }
        ggml_kiln::ka_kda_conv_t ka = {};
        ka.state_va  = vast + qkv * cs_bytes;
        ka.x_va      = vax;
        ka.w_va      = vaw;
        ka.y_va      = vad + qkv * y_stride;
        ka.snew_va   = snew_base + qkv * cs_bytes;
        ka.snap_va   = snap_base + qkv * cs_bytes;
        ka.d_conv    = d_conv;
        ka.d_inner   = d_inner;
        ka.n_t       = n_t;
        ka.n_snap    = n_snap;
        ka.st_stride = st_stride;
        ka.n_r       = n_r;
        kiln_gpu_buffer * bufs[5] = { bost, box, bow, bod, s_out_bo_override };
        uint32_t nbufs = s_out_bo_override ? 5u : 4u;
        int rc = launch_async_locked(state, state->kernels.kda_conv_f32,
                                     64u, div_ceil_u32(d_inner, 64u), n_seqs,
                                     &ka, bufs, nbufs, barrier ? 2 : 0);
        if (rc != 0) return GGML_STATUS_FAILED;
        barrier = 0;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status launch_kda_step_locked(kiln_device_state * state,
                                               struct ggml_tensor * op,
                                               uint64_t s_out_va_override,
                                               kiln_gpu_buffer * s_out_bo_override,
                                               uint64_t s_final_va_override = 0,
                                               kiln_gpu_buffer * s_final_bo_override = nullptr,
                                               bool s_out_is_f16 = false) {
    const struct ggml_tensor * s    = op->src[0];
    const struct ggml_tensor * q    = op->src[1];
    const struct ggml_tensor * k    = op->src[2];
    const struct ggml_tensor * v    = op->src[3];
    const struct ggml_tensor * gk   = op->src[4];
    const struct ggml_tensor * beta = op->src[5];
    const float eps         = ggml_get_op_params_f32(op, 0);
    const float scale       = ggml_get_op_params_f32(op, 1);
    const float lower_bound = ggml_get_op_params_f32(op, 2);
    const float gated_f     = ggml_get_op_params_f32(op, 3);
    const int32_t op_flags  = ggml_get_op_params_i32(op, 4);
    const bool gated        = (gated_f != 0.0f);

    uint64_t vas = 0, vaq = 0, vak = 0, vav = 0, vag = 0, vab = 0, vadt = 0, vaap = 0, vad = 0;
    kiln_gpu_buffer * bos = nullptr, * boq = nullptr, * bok = nullptr, * bov = nullptr;
    kiln_gpu_buffer * bog = nullptr, * bob = nullptr, * bodt = nullptr, * boap = nullptr, * bod = nullptr;
    if (!resolve_tensor_va(s,    vas, bos) || !resolve_tensor_va(q,    vaq, boq) ||
        !resolve_tensor_va(k,    vak, bok) || !resolve_tensor_va(v,    vav, bov) ||
        !resolve_tensor_va(gk,   vag, bog) || !resolve_tensor_va(beta, vab, bob) ||
        !resolve_tensor_va(op,   vad, bod)) {
        return GGML_STATUS_FAILED;
    }
    if (gated) {
        if (!resolve_tensor_va(op->src[6], vadt, bodt) ||
            !resolve_tensor_va(op->src[7], vaap, boap)) {
            return GGML_STATUS_FAILED;
        }
    }
    const uint32_t S_v = static_cast<uint32_t>(s->ne[0]);
    const uint32_t S_k = static_cast<uint32_t>(s->ne[1]);
    const uint32_t H   = static_cast<uint32_t>(s->ne[2]);
    const uint32_t B   = static_cast<uint32_t>(s->ne[3]);
    const uint32_t T   = static_cast<uint32_t>(q->ne[2]);
    if (S_v == 0 || S_k == 0 || H == 0 || B == 0 || T == 0) return GGML_STATUS_SUCCESS;

    uint32_t stype = 0u;
    if (s->type == GGML_TYPE_F16) stype = 1u;
    else if (s->type == GGML_TYPE_BF16) stype = 2u;

    uint32_t flags = (static_cast<uint32_t>(op_flags) & 3u) |
                     (gk->ne[0] == 1 ? 4u : 0u) |
                     (gated ? 8u : 0u);

    ggml_kiln::ka_kda_step_t ka = {};
    ka.s_va          = vas;
    ka.q_va          = vaq;
    ka.k_va          = vak;
    ka.v_va          = vav;
    ka.gk_va         = vag;
    ka.beta_va       = vab;
    ka.dtp_va        = vadt;
    ka.ap_va         = vaap;
    ka.dst_va        = vad;
    ka.S_v           = S_v;
    ka.S_k           = S_k;
    ka.H             = H;
    ka.H_k           = static_cast<uint32_t>(q->ne[1]);
    ka.T             = T;
    ka.s_type        = stype;
    ka.flags         = flags;
    ka.eps           = eps;
    ka.scale         = scale;
    ka.lower_bound   = lower_bound;
    ka.q_nb1         = static_cast<uint32_t>(q->nb[1]);
    ka.q_nb2         = static_cast<uint32_t>(q->nb[2]);
    ka.q_nb3         = static_cast<uint32_t>(q->nb[3]);
    ka.k_nb1         = static_cast<uint32_t>(k->nb[1]);
    ka.k_nb2         = static_cast<uint32_t>(k->nb[2]);
    ka.k_nb3         = static_cast<uint32_t>(k->nb[3]);
    ka.v_nb1         = static_cast<uint32_t>(v->nb[1]);
    ka.v_nb2         = static_cast<uint32_t>(v->nb[2]);
    ka.v_nb3         = static_cast<uint32_t>(v->nb[3]);
    ka.gk_nb1        = static_cast<uint32_t>(gk->nb[1]);
    ka.gk_nb2        = static_cast<uint32_t>(gk->nb[2]);
    ka.gk_nb3        = static_cast<uint32_t>(gk->nb[3]);
    ka.beta_nb0      = static_cast<uint32_t>(beta->nb[0]);
    ka.beta_nb2      = static_cast<uint32_t>(beta->nb[2]);
    ka.beta_nb3      = static_cast<uint32_t>(beta->nb[3]);
    ka.o_total_elems = S_v * H * T * B;
    ka.s_out_va      = s_out_va_override;
    if (!gated && s_final_va_override) {
        ka.dtp_va = s_final_va_override;
    }

    kiln_gpu_buffer * bufs[10] = { bos, boq, bok, bov, bog, bob, bod, bodt, boap, s_out_bo_override };
    uint32_t nbufs = gated ? (s_out_bo_override ? 10u : 9u) : 7u;
    if (!gated) {
        if (s_out_bo_override)   bufs[nbufs++] = s_out_bo_override;
        if (s_final_bo_override) bufs[nbufs++] = s_final_bo_override;
    }
    const bool use_reg128_f16 = s_out_is_f16 && (state->kernels.kda_step_reg128_f16s >= 0) &&
                                S_v == 128u && S_k == 128u && stype == 1u &&
                                !gated && ((flags & 4u) != 0u);
    const bool use_reg128 = !s_out_is_f16 && (state->kernels.kda_step_reg128_f32 >= 0) &&
                            S_v == 128u && S_k == 128u && stype == 0u &&
                            !gated && ((flags & 4u) != 0u);
    int rc = use_reg128_f16
        ? launch_async_locked(state, state->kernels.kda_step_reg128_f16s,
                              128u, 4u, H, &ka, bufs, nbufs, 4, B)
        : (use_reg128
            ? launch_async_locked(state, state->kernels.kda_step_reg128_f32,
                                  128u, 4u, H, &ka, bufs, nbufs, 4, B)
            : launch_async_locked(state, state->kernels.kda_step_f32,
                                  128u, H, B, &ka, bufs, nbufs, 1));
    return rc == 0 ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static bool ranges_overlap(const kiln_va_range & a, const kiln_va_range & b) {
    return a.lo < b.hi && b.lo < a.hi;
}

static void record_dirty_range_locked(kiln_device_state * state, const kiln_va_range & r) {
    state->dirty_ranges.push_back(r);
    for (int s = 0; s < 4; ++s) {
        if (state->moe_plan[s].ids_va &&
            r.lo <= state->moe_plan[s].ids_va && state->moe_plan[s].ids_va < r.hi) {
            state->moe_plan[s].ids_va = 0;
        }
    }
    for (int s = 0; s < 16; ++s) {
        if (state->q8_1_cache[s].x_va &&
            ranges_overlap(r, kiln_va_range{state->q8_1_cache[s].x_va,
                                              state->q8_1_cache[s].x_va + state->q8_1_cache[s].x_bytes})) {
            state->q8_1_cache[s].x_va = 0;
        }
        if (state->q8_pq_cache[s].x_va &&
            ranges_overlap(r, kiln_va_range{state->q8_pq_cache[s].x_va,
                                              state->q8_pq_cache[s].x_va + state->q8_pq_cache[s].x_bytes})) {
            state->q8_pq_cache[s].x_va = 0;
        }
    }
    for (int s = 0; s < 4; ++s) {
        if (state->fwht_f32_cache[s].x_va &&
            ranges_overlap(r, kiln_va_range{state->fwht_f32_cache[s].x_va,
                                              state->fwht_f32_cache[s].x_va + state->fwht_f32_cache[s].x_bytes})) {
            state->fwht_f32_cache[s].x_va = 0;
        }
    }
}

static bool check_hazard_ranges(const kiln_device_state * state,
                                const kiln_va_range * dsts, int n_dsts,
                                const kiln_va_range * srcs, int n_srcs) {
    if (state->dirty_ranges.empty() && state->read_ranges.empty()) return false;
    for (int d = 0; d < n_dsts; ++d) {
        for (const auto & dr : state->dirty_ranges) {
            if (ranges_overlap(dsts[d], dr)) return true;
        }
        for (const auto & rr : state->read_ranges) {
            if (ranges_overlap(dsts[d], rr)) return true;
        }
    }
    for (int s = 0; s < n_srcs; ++s) {
        for (const auto & dr : state->dirty_ranges) {
            if (ranges_overlap(srcs[s], dr)) return true;
        }
    }
    return false;
}

static void build_cgraph_hash128(const struct ggml_cgraph * cgraph,
                                 uint64_t & out_h1,
                                 uint64_t & out_h2) {
    uint64_t h1 = 14695981039346656037ULL ^ static_cast<uint64_t>(cgraph->n_nodes);
    uint64_t h2 = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(cgraph->n_nodes) * 0xbf58476d1ce4e5b9ULL);
    uint64_t h3 = 0x94d049bb133111ebULL;
    uint64_t h4 = 0x517cc1b727220a95ULL;
    const int n_nodes = cgraph->n_nodes;
    struct ggml_tensor * const * nodes = cgraph->nodes;
    for (int i = 0; i < n_nodes; ++i) {
        const struct ggml_tensor * n = nodes[i];
        if (!n) continue;
        const enum ggml_op op = n->op;
        if (op == GGML_OP_NONE || op == GGML_OP_RESHAPE ||
            op == GGML_OP_VIEW || op == GGML_OP_PERMUTE ||
            op == GGML_OP_TRANSPOSE) {
            continue;
        }
        const uint64_t a = (static_cast<uint64_t>(op) << 32) | (static_cast<uint64_t>(n->type) << 16) | static_cast<uint64_t>(i & 0xffff);
        const uint64_t b = reinterpret_cast<uintptr_t>(n->data) ^ (static_cast<uint64_t>(n->ne[0]) << 23) ^ (static_cast<uint64_t>(n->ne[1]) << 43) ^ static_cast<uint64_t>(n->ne[2]);
        const uint64_t p = (static_cast<uint64_t>(n->nb[1]) << 17) ^ (static_cast<uint64_t>(n->nb[2]) << 37) ^ static_cast<uint64_t>(n->ne[3]);
        const uint32_t * op32 = reinterpret_cast<const uint32_t *>(n->op_params);
        uint64_t q = 0;
        for (int oi = 0; oi < 8; ++oi) {
            const uint64_t w = static_cast<uint64_t>(op32[oi * 2]) |
                               (static_cast<uint64_t>(op32[oi * 2 + 1]) << 32);
            if (w) {
                q ^= w * (0x9e3779b97f4a7c15ULL + static_cast<uint64_t>(oi) * 0xbf58476d1ce4e5b9ULL);
                q = (q << 17) | (q >> 47);
            }
        }
        for (int s = 0; s < 4; ++s) {
            const struct ggml_tensor * src = n->src[s];
            if (!src) break;
            q ^= (reinterpret_cast<uintptr_t>(src->data) + static_cast<uint64_t>(src->ne[0]) * 1315423911ULL +
                  (static_cast<uint64_t>(src->ne[1]) << 32) + (static_cast<uint64_t>(src->nb[1]) << 12) +
                  (static_cast<uint64_t>(src->type) << 56));
            q = (q << 13) | (q >> 51);
        }
        h1 = (h1 ^ a) * 0xbf58476d1ce4e5b9ULL;
        h2 = (h2 ^ b) * 0x94d049bb133111ebULL;
        h3 = (h3 ^ p) * 0x9e3779b97f4a7c15ULL;
        h4 = (h4 ^ q) * 1099511628211ULL;
    }
    h1 ^= (h3 >> 29) ^ (h3 << 19);
    h2 ^= (h4 >> 31) ^ (h4 << 17);
    out_h1 = h1 * 0xbf58476d1ce4e5b9ULL ^ (h2 >> 32);
    out_h2 = h2 * 0x94d049bb133111ebULL ^ (h1 >> 32);
}

static enum ggml_status ggml_backend_kiln_graph_compute(ggml_backend_t backend,
                                                          struct ggml_cgraph * cgraph) {
    auto * bctx = static_cast<kiln_backend_context *>(backend->context);
    kiln_device_state * state = bctx->state;
    if (!state || !state->available || !state->gpu) {
        return GGML_STATUS_FAILED;
    }

    static const bool sync_op        = (std::getenv("GGML_KILN_SYNC_OP") != nullptr);
    static const bool sync_graph     = (std::getenv("GGML_KILN_SYNC_GRAPH") != nullptr);
    static const bool force_barrier  = (std::getenv("GGML_KILN_FORCE_BARRIER") != nullptr);
    static const bool disable_fusion = (std::getenv("GGML_KILN_DISABLE_FUSION") != nullptr);
    static const bool collect_stats  = (std::getenv("GGML_KILN_STATS") != nullptr);
    static const bool profile_ops    = (std::getenv("GGML_KILN_PROFILE") != nullptr);
    static const bool no_graph       = (std::getenv("GGML_KILN_NO_GRAPH") != nullptr || std::getenv("GGML_KILN_KPROFILE") != nullptr);

    std::lock_guard<std::mutex> lock(state->mutex);
    std::chrono::steady_clock::time_point enq_t0;
    if (collect_stats || profile_ops) {
        enq_t0 = std::chrono::steady_clock::now();
        state->prof_graphs++;
    }

    // Fast path: AQL/PM4_IB Graph Capture & Replay for repeated compute graphs!
    const bool use_graph = !no_graph && !profile_ops && !sync_op && !sync_graph && (cgraph->n_nodes >= 16);
    uint64_t cur_hash = 0, cur_hash2 = 0;
    if (use_graph) {
        build_cgraph_hash128(cgraph, cur_hash, cur_hash2);
        for (int g = 0; g < kiln_device_state::MAX_CAPTURED_GRAPHS; ++g) {
            auto & e = state->captured_graphs[g];
            if (e.graph && e.hash == cur_hash && e.hash2 == cur_hash2 && e.n_nodes == cgraph->n_nodes) {
                int rrc = kiln_gpu_graph_replay(state->gpu, e.graph);
                if (rrc == 0) {
                    e.last_use = ++state->captured_graph_tick;
                    state->pending_async = true;
                    state->dirty_ranges.clear();
                    state->read_ranges.clear();
                    if (collect_stats) {
                        state->prof_graph_replays++;
                        state->prof_launches += kiln_gpu_graph_count(e.graph);
                        state->prof_cpu_enq_ns += static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - enq_t0).count());
                    }
                    return GGML_STATUS_SUCCESS;
                }
            }
        }
    }

    const uint64_t start_alloc_gen = state->buf_alloc_gen;
    kiln_gpu_graph * cap_graph = nullptr;
    if (use_graph) {
        if (kiln_gpu_graph_begin(state->gpu, &cap_graph) != 0) {
            cap_graph = nullptr;
        }
    }
    struct cap_graph_guard {
        kiln_gpu_graph *& g;
        ~cap_graph_guard() { if (g) { kiln_gpu_graph_destroy(g); g = nullptr; } }
    } cap_guard{ cap_graph };

    state->graph_first_dispatch = true;
    state->gl1_dirty = false;
    for (int s = 0; s < 4; ++s) state->moe_plan[s].ids_va = 0;
    for (int s = 0; s < 16; ++s) { state->q8_1_cache[s].x_va = 0; state->q8_pq_cache[s].x_va = 0; } for (int s = 0; s < 4; ++s) state->fwht_f32_cache[s].x_va = 0;
    if (!state->pending_async) {
        state->dirty_ranges.clear();
        state->read_ranges.clear();
    }
    state->prefer_q8_pq = false;
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * tn = cgraph->nodes[j];
        if ((tn->op == GGML_OP_MUL_MAT || tn->op == GGML_OP_MUL_MAT_ID) && tn->src[0] && tn->src[0]->type == GGML_TYPE_PQ4_1) {
            state->prefer_q8_pq = true;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if (ggml_is_empty(node)) {
            continue;
        }
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
            node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE ||
            node->op == GGML_OP_TRANSPOSE) {
            continue;
        }

        // --------------------------------------------------------------------
        // Graph-level op fusion (zero ggml core changes)
        // --------------------------------------------------------------------
        if (!disable_fusion) {
            // Pattern 0A: Fused ZAYA Router MLP + Softmax + BalBias + TopK(k=1) + Skip-Mask (22 nodes -> 1 kernel!)
            if (node->op == GGML_OP_RMS_NORM && i + 21 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op  == GGML_OP_MUL &&
                cgraph->nodes[i + 2]->op  == GGML_OP_MUL_MAT &&
                cgraph->nodes[i + 9]->op  == GGML_OP_SOFT_MAX &&
                cgraph->nodes[i + 12]->op == GGML_OP_ARGSORT &&
                cgraph->nodes[i + 21]->op == GGML_OP_CPY) {
                static const ggml_op ops22[22] = {
                    GGML_OP_RMS_NORM, GGML_OP_MUL,
                    GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_UNARY,
                    GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL_MAT,
                    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                    GGML_OP_GET_ROWS, GGML_OP_CPY, GGML_OP_SCALE, GGML_OP_CLAMP, GGML_OP_RESHAPE,
                    GGML_OP_MUL, GGML_OP_CLAMP, GGML_OP_CPY,
                };
                const int outs2[2] = { i + 19, i + 21 };
                if (ggml_can_fuse_subgraph(cgraph, i, 22, ops22, outs2, 2)) {
                    const ggml_tensor * n_rms   = cgraph->nodes[i + 0];
                    const ggml_tensor * n_mul   = cgraph->nodes[i + 1];
                    const ggml_tensor * n_fc1   = cgraph->nodes[i + 2];
                    const ggml_tensor * n_b1    = cgraph->nodes[i + 3];
                    const ggml_tensor * n_g1    = cgraph->nodes[i + 4];
                    const ggml_tensor * n_fc2   = cgraph->nodes[i + 5];
                    const ggml_tensor * n_b2    = cgraph->nodes[i + 6];
                    const ggml_tensor * n_g2    = cgraph->nodes[i + 7];
                    const ggml_tensor * n_out   = cgraph->nodes[i + 8];
                    const ggml_tensor * n_sm    = cgraph->nodes[i + 9];
                    const ggml_tensor * n_sm3   = cgraph->nodes[i + 10];
                    const ggml_tensor * n_bias  = cgraph->nodes[i + 11];
                    const ggml_tensor * n_as    = cgraph->nodes[i + 12];
                    const ggml_tensor * n_sel   = cgraph->nodes[i + 13];
                    const ggml_tensor * n_gr    = cgraph->nodes[i + 14];
                    const ggml_tensor * n_idxf  = cgraph->nodes[i + 15];
                    const ggml_tensor * n_vsc   = cgraph->nodes[i + 16];
                    const ggml_tensor * n_vcl   = cgraph->nodes[i + 17];
                    const ggml_tensor * n_vf    = cgraph->nodes[i + 18];
                    ggml_tensor       * out_w_t = cgraph->nodes[i + 19];
                    const ggml_tensor * n_icl   = cgraph->nodes[i + 20];
                    ggml_tensor       * out_i_t = cgraph->nodes[i + 21];

                    const ggml_tensor * x      = n_rms->src[0];
                    const ggml_tensor * norm_w = (n_mul->src[0] == n_rms) ? n_mul->src[1] : ((n_mul->src[1] == n_rms) ? n_mul->src[0] : nullptr);
                    const ggml_tensor * fc1    = (n_fc1->src[1] == n_mul) ? n_fc1->src[0] : nullptr;
                    const ggml_tensor * fc1_b  = (n_b1->src[0]  == n_fc1) ? n_b1->src[1]  : ((n_b1->src[1] == n_fc1) ? n_b1->src[0] : nullptr);
                    const ggml_tensor * fc2    = (n_g1->src[0]  == n_b1 && n_fc2->src[1] == n_g1) ? n_fc2->src[0] : nullptr;
                    const ggml_tensor * fc2_b  = (n_b2->src[0]  == n_fc2) ? n_b2->src[1]  : ((n_b2->src[1] == n_fc2) ? n_b2->src[0] : nullptr);
                    const ggml_tensor * out_w  = (n_g2->src[0]  == n_b2 && n_out->src[1] == n_g2) ? n_out->src[0] : nullptr;
                    const ggml_tensor * bal_b  = (n_bias->src[0] == n_sm) ? n_bias->src[1] : ((n_bias->src[1] == n_sm) ? n_bias->src[0] : nullptr);

                    float sc_m = 0.0f, sc_b = 0.0f, c0_min = 0.0f, c0_max = 0.0f, c1_min = 0.0f, c1_max = 0.0f;
                    std::memcpy(&sc_m,   (const float *) n_vsc->op_params + 0, sizeof(float));
                    std::memcpy(&sc_b,   (const float *) n_vsc->op_params + 1, sizeof(float));
                    std::memcpy(&c0_min, (const float *) n_vcl->op_params + 0, sizeof(float));
                    std::memcpy(&c0_max, (const float *) n_vcl->op_params + 1, sizeof(float));
                    std::memcpy(&c1_min, (const float *) n_icl->op_params + 0, sizeof(float));
                    std::memcpy(&c1_max, (const float *) n_icl->op_params + 1, sizeof(float));
                    int32_t sort_order = -1;
                    std::memcpy(&sort_order, n_as->op_params, sizeof(sort_order));

                    const int64_t d       = x ? x->ne[0] : 0;
                    const int64_t n_out_c = out_w ? out_w->ne[1] : 0;
                    const bool ok =
                        x && norm_w && fc1 && fc1_b && fc2 && fc2_b && out_w && bal_b &&
                        d == 256 && n_out_c >= 2 && n_out_c <= 32 &&
                        n_sel->ne[0] == 1 && sort_order == GGML_SORT_ORDER_DESC &&
                        n_sm->src[0] == n_out && n_sm->src[1] == nullptr && n_sm3->src[0] == n_sm &&
                        n_as->src[0] == n_bias && n_sel->src[0] == n_as && n_sel->view_offs == 0 &&
                        n_gr->src[0] == n_sm3 && n_gr->src[1] == n_sel &&
                        n_idxf->src[0] == n_sel && n_idxf->type == GGML_TYPE_F32 &&
                        n_vsc->src[0] == n_idxf && sc_m == -1.0f && sc_b == float(n_out_c - 1) &&
                        n_vcl->src[0] == n_vsc && c0_min == 0.0f && c0_max == 1.0f &&
                        n_vf->src[0] == n_vcl &&
                        ((out_w_t->src[0] == n_gr && out_w_t->src[1] == n_vf) ||
                         (out_w_t->src[1] == n_gr && out_w_t->src[0] == n_vf)) &&
                        n_icl->src[0] == n_idxf && c1_min == 0.0f && c1_max == float(n_out_c - 2) &&
                        out_i_t->src[0] == n_icl && out_i_t->type == GGML_TYPE_I32 &&
                        out_w_t->type == GGML_TYPE_F32 && ggml_is_contiguous(out_w_t) && ggml_is_contiguous(out_i_t) &&
                        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
                        (x->ne[1] == 1 || (x->ne[1] >= 8 && x->ne[1] <= 64)) && x->ne[2] == 1 && x->ne[3] == 1 &&
                        ggml_get_unary_op(n_g1) == GGML_UNARY_OP_GELU_ERF &&
                        ggml_get_unary_op(n_g2) == GGML_UNARY_OP_GELU_ERF &&
                        norm_w->type == GGML_TYPE_F32 && ggml_is_contiguous(norm_w) && norm_w->ne[0] == d && norm_w->ne[1] == 1 &&
                        fc1->type == GGML_TYPE_F32 && ggml_is_contiguous(fc1) && fc1->ne[0] == d && fc1->ne[1] == d && fc1->ne[2] == 1 &&
                        fc1_b->type == GGML_TYPE_F32 && ggml_is_contiguous(fc1_b) && fc1_b->ne[0] == d && fc1_b->ne[1] == 1 &&
                        fc2->type == GGML_TYPE_F32 && ggml_is_contiguous(fc2) && fc2->ne[0] == d && fc2->ne[1] == d && fc2->ne[2] == 1 &&
                        fc2_b->type == GGML_TYPE_F32 && ggml_is_contiguous(fc2_b) && fc2_b->ne[0] == d && fc2_b->ne[1] == 1 &&
                        out_w->type == GGML_TYPE_F32 && ggml_is_contiguous(out_w) && out_w->ne[0] == d && out_w->ne[2] == 1 &&
                        bal_b->type == GGML_TYPE_F32 && ggml_is_contiguous(bal_b) && bal_b->ne[0] == n_out_c && bal_b->ne[1] == 1 &&
                        out_w_t->data != x->data && out_i_t->data != x->data && out_w_t->data != out_i_t->data;
                    if (ok) {
                        uint64_t vax=0, vanw=0, vaf1=0, vab1=0, vaf2=0, vab2=0, vaow=0, vabb=0, vaowd=0, vaoiw=0;
                        kiln_gpu_buffer *box=nullptr,*bonw=nullptr,*bof1=nullptr,*bob1=nullptr,*bof2=nullptr,*bob2=nullptr,*boow=nullptr,*bobb=nullptr,*boowd=nullptr,*booiw=nullptr;
                        if (resolve_tensor_va(x, vax, box) && resolve_tensor_va(norm_w, vanw, bonw) &&
                            resolve_tensor_va(fc1, vaf1, bof1) && resolve_tensor_va(fc1_b, vab1, bob1) &&
                            resolve_tensor_va(fc2, vaf2, bof2) && resolve_tensor_va(fc2_b, vab2, bob2) &&
                            resolve_tensor_va(out_w, vaow, boow) && resolve_tensor_va(bal_b, vabb, bobb) &&
                            resolve_tensor_va(out_w_t, vaowd, boowd) && resolve_tensor_va(out_i_t, vaoiw, booiw)) {
                            kiln_va_range dsts[2], srcs[8];
                            int nd = 0, ns = 0;
                            if (resolve_tensor_va_range(out_w_t, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(out_i_t, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(x, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(norm_w, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(fc1, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(fc1_b, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(fc2, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(fc2_b, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(out_w, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(bal_b, srcs[ns])) ++ns;
                            bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                            state->cur_barrier = need_b ? 1 : 0;
                            state->cur_issued_barrier = false;
                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                            std::chrono::steady_clock::time_point t0;
                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                            int rc = 0;
                            if (x->ne[1] == 1) {
                                if (!state->svdq_z_bo || state->svdq_z_sz < 4096u) {
                                    ensure_idle_locked(state);
                                    clear_captured_graphs_locked(state);
                                    if (state->svdq_z_bo) {
                                        kiln_gpu_buffer_free(state->svdq_z_bo);
                                        state->svdq_z_bo = nullptr;
                                        state->svdq_z_sz = 0;
                                    }
                                    if (kiln_gpu_buffer_alloc(state->gpu, 4096u, KILN_GPU_HEAP_GTT, &state->svdq_z_bo) != 0) {
                                        return GGML_STATUS_FAILED;
                                    }
                                    state->svdq_z_sz = 4096u;
                                }
                                kiln_gpu_buffer * boscr = state->svdq_z_bo;
                                const uint64_t vascr = kiln_gpu_buffer_address(boscr);
                                const uint64_t vah1  = vascr + 512u;
                                const uint64_t vah2  = vascr + 1536u;
                                ggml_kiln::ka_zaya_router_fc1_t k1 = {};
                                k1.x_va      = vax;
                                k1.norm_w_va = vanw;
                                k1.fc1_va    = vaf1;
                                k1.fc1_b_va  = vab1;
                                k1.dst_va    = vah1;
                                k1.eps       = ggml_get_op_params_f32(n_rms, 0);
                                kiln_gpu_buffer * b1[5] = { box, bonw, bof1, bob1, boscr };
                                rc = launch_async_locked(state, state->kernels.zaya_router_fc1_bs1,
                                                         128u, 64u, 1u, &k1, b1, 5u, 4);
                                if (rc == 0) {
                                    ggml_kiln::ka_zaya_router_fc2_t k2 = {};
                                    k2.x_va     = vah1;
                                    k2.fc2_va   = vaf2;
                                    k2.fc2_b_va = vab2;
                                    k2.dst_va   = vah2;
                                    kiln_gpu_buffer * b2[4] = { boscr, bof2, bob2, boscr };
                                    rc = launch_async_locked(state, state->kernels.zaya_router_fc2_bs1,
                                                             128u, 64u, 1u, &k2, b2, 4u, 2);
                                }
                                if (rc == 0) {
                                    ggml_kiln::ka_zaya_router_out_topk1_t k3 = {};
                                    k3.x_va         = vah2;
                                    k3.out_w_va     = vaow;
                                    k3.bal_b_va     = vabb;
                                    k3.out_w_dst_va = vaowd;
                                    k3.out_i_dst_va = vaoiw;
                                    k3.n_out        = static_cast<uint32_t>(n_out_c);
                                    kiln_gpu_buffer * b3[5] = { boscr, boow, bobb, boowd, booiw };
                                    rc = launch_async_locked(state, state->kernels.zaya_router_out_topk1_bs1,
                                                             256u, 1u, 1u, &k3, b3, 5u, 2);
                                }
                            } else {
                                ggml_kiln::ka_zaya_router_topk1_t ka = {};
                                ka.x_va         = vax;
                                ka.norm_w_va    = vanw;
                                ka.fc1_va       = vaf1;
                                ka.fc1_b_va     = vab1;
                                ka.fc2_va       = vaf2;
                                ka.fc2_b_va     = vab2;
                                ka.out_w_va     = vaow;
                                ka.bal_b_va     = vabb;
                                ka.out_w_dst_va = vaowd;
                                ka.out_i_dst_va = vaoiw;
                                ka.n_out        = static_cast<uint32_t>(n_out_c);
                                ka.eps          = ggml_get_op_params_f32(n_rms, 0);
                                ka.x_nb1        = static_cast<uint32_t>(x->nb[1]);
                                kiln_gpu_buffer * bufs[10] = { box, bonw, bof1, bob1, bof2, bob2, boow, bobb, boowd, booiw };
                                rc = launch_async_locked(state, state->kernels.zaya_router_mlp_topk1_d256,
                                                         256u, static_cast<uint32_t>(x->ne[1]), 1u,
                                                         &ka, bufs, 10u, 4);
                            }
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                            if (profile_ops) {
                                (void) kiln_gpu_flush(state->gpu);
                                ensure_idle_locked(state);
                                state->prof_op_ns[GGML_OP_ARGSORT] += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                            }
                            if (collect_stats || profile_ops) {
                                state->prof_op_nodes[GGML_OP_ARGSORT]++;
                                state->prof_op_launches[GGML_OP_ARGSORT] += (state->prof_launches - lb);
                                state->prof_op_barriers[GGML_OP_ARGSORT] += (state->prof_barriers - bb);
                            }
                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                            for (int di = 0; di < nd; ++di) record_dirty_range_locked(state, dsts[di]);
                            for (int si = 0; si < ns; ++si) state->read_ranges.push_back(srcs[si]);
                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                            i += 21;
                            continue;
                        }
                    }
                }
            }

            // Pattern 0B: Fused bs=1 ZAYA CCA QK mega-kernel (52 nodes including BOTH Q & K RoPE -> 1 kernel!)
            if (node->op == GGML_OP_GET_ROWS && i + 51 < cgraph->n_nodes &&
                cgraph->nodes[i + 2]->op  == GGML_OP_CONCAT &&
                cgraph->nodes[i + 4]->op  == GGML_OP_CONCAT &&
                cgraph->nodes[i + 7]->op  == GGML_OP_CPY &&
                cgraph->nodes[i + 10]->op == GGML_OP_CPY &&
                cgraph->nodes[i + 30]->op == GGML_OP_ADD &&
                cgraph->nodes[i + 40]->op == GGML_OP_ROPE &&
                cgraph->nodes[i + 50]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 51]->op == GGML_OP_ROPE) {
                static const int t_idxs[44] = {
                     0,  1,  2,  3,  4,  5,  7,
                     9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30,
                    33, 34, 35, 36, 37, 38, 39, 40,
                    41, 42, 43, 44, 45, 46, 47, 48,
                };
                int     idxs[46];
                ggml_op ops[46];
                for (int p = 0; p < 44; ++p) {
                    idxs[p] = i + t_idxs[p];
                    ops[p]  = cgraph->nodes[idxs[p]]->op;
                }
                idxs[44] = i + 50;
                ops[44]  = GGML_OP_MUL;
                idxs[45] = i + 51;
                ops[45]  = GGML_OP_ROPE;
                const int outs3[3] = { i + 7, i + 40, i + 51 };
                if (ggml_can_fuse_subgraph_ext(cgraph, idxs, 46, ops, outs3, 3)) {
                    const ggml_tensor * conv_rs   = cgraph->nodes[i + 0];
                    const ggml_tensor * prev_conv = cgraph->nodes[i + 1];
                    const ggml_tensor * qk_flat   = cgraph->nodes[i + 2];
                    const ggml_tensor * qk_3d     = cgraph->nodes[i + 3];
                    const ggml_tensor * qk_pad    = cgraph->nodes[i + 4];
                    const ggml_tensor * new_conv  = cgraph->nodes[i + 5];
                    ggml_tensor       * dst_conv  = cgraph->nodes[i + 6];
                    const ggml_tensor * cpy_conv  = cgraph->nodes[i + 7];
                    const ggml_tensor * w0        = cgraph->nodes[i + 8];
                    const ggml_tensor * x_dw0     = cgraph->nodes[i + 9];
                    const ggml_tensor * cast_dw   = cgraph->nodes[i + 10];
                    const ggml_tensor * tr_dw     = cgraph->nodes[i + 11];
                    const ggml_tensor * cont_dw   = cgraph->nodes[i + 12];
                    const ggml_tensor * w_dw0     = cgraph->nodes[i + 13];
                    const ggml_tensor * mul0      = cgraph->nodes[i + 14];
                    const ggml_tensor * x_dw1     = cgraph->nodes[i + 15];
                    const ggml_tensor * w_dw1     = cgraph->nodes[i + 16];
                    const ggml_tensor * mul1      = cgraph->nodes[i + 17];
                    const ggml_tensor * add_dw    = cgraph->nodes[i + 18];
                    const ggml_tensor * h_dw      = cgraph->nodes[i + 19];
                    const ggml_tensor * hd4       = cgraph->nodes[i + 20];
                    const ggml_tensor * sl0       = cgraph->nodes[i + 21];
                    const ggml_tensor * mm0       = cgraph->nodes[i + 23];
                    const ggml_tensor * w1        = cgraph->nodes[i + 24];
                    const ggml_tensor * sl1       = cgraph->nodes[i + 25];
                    const ggml_tensor * mm1       = cgraph->nodes[i + 27];
                    const ggml_tensor * add01     = cgraph->nodes[i + 28];
                    const ggml_tensor * hout      = cgraph->nodes[i + 29];
                    const ggml_tensor * h_grp     = cgraph->nodes[i + 30];
                    const ggml_tensor * q_4d      = cgraph->nodes[i + 31];
                    const ggml_tensor * k_4d      = cgraph->nodes[i + 32];
                    const ggml_tensor * add_qk    = cgraph->nodes[i + 33];
                    const ggml_tensor * sc_qk     = cgraph->nodes[i + 34];
                    const ggml_tensor * q_res     = cgraph->nodes[i + 35];
                    const ggml_tensor * q_conv_v  = cgraph->nodes[i + 36];
                    const ggml_tensor * q_conv_3d = cgraph->nodes[i + 37];
                    const ggml_tensor * add_q     = cgraph->nodes[i + 38];
                    const ggml_tensor * q_norm    = cgraph->nodes[i + 39];
                    ggml_tensor       * out_q     = cgraph->nodes[i + 40];
                    const ggml_tensor * perm_k    = cgraph->nodes[i + 41];
                    const ggml_tensor * cont_k    = cgraph->nodes[i + 42];
                    const ggml_tensor * mean_k    = cgraph->nodes[i + 43];
                    const ggml_tensor * k_res     = cgraph->nodes[i + 44];
                    const ggml_tensor * k_conv_v  = cgraph->nodes[i + 45];
                    const ggml_tensor * k_conv_3d = cgraph->nodes[i + 46];
                    const ggml_tensor * add_k     = cgraph->nodes[i + 47];
                    const ggml_tensor * k_norm    = cgraph->nodes[i + 48];
                    const ggml_tensor * qk_t_3d   = cgraph->nodes[i + 49];
                    const ggml_tensor * k_mul     = cgraph->nodes[i + 50];
                    ggml_tensor       * out_k     = cgraph->nodes[i + 51];

                    const ggml_tensor * conv_states = conv_rs->src[0];
                    const ggml_tensor * s_copy_main = conv_rs->src[1];
                    const ggml_tensor * q_proj      = qk_flat->src[0];
                    const ggml_tensor * k_proj      = qk_flat->src[1];
                    const ggml_tensor * w_dw        = cast_dw->src[0];
                    const ggml_tensor * dw_bias     = (h_dw->src[0] == add_dw) ? h_dw->src[1] : ((h_dw->src[1] == add_dw) ? h_dw->src[0] : nullptr);
                    const ggml_tensor * w_grp       = (w0->op == GGML_OP_VIEW) ? w0->src[0] : nullptr;
                    const ggml_tensor * grp_bias    = (h_grp->src[0] == hout) ? h_grp->src[1] : ((h_grp->src[1] == hout) ? h_grp->src[0] : nullptr);
                    const ggml_tensor * qk_tmp      = (qk_t_3d->op == GGML_OP_RESHAPE) ? qk_t_3d->src[0] : nullptr;
                    const ggml_tensor * inp_pos     = out_q->src[1];

                    float s_mul = 0.0f, s_bias = 0.0f, eps_q = 0.0f, eps_k = 0.0f;
                    std::memcpy(&s_mul,  (const float *) sc_qk->op_params + 0, sizeof(float));
                    std::memcpy(&s_bias, (const float *) sc_qk->op_params + 1, sizeof(float));
                    std::memcpy(&eps_q,  q_norm->op_params, sizeof(float));
                    std::memcpy(&eps_k,  k_norm->op_params, sizeof(float));
                    const int n_rot      = ((const int32_t *) out_q->op_params)[1];
                    const int rope_mode  = ((const int32_t *) out_q->op_params)[2];
                    float freq_base = 0.0f, freq_scale = 0.0f, ext_factor = 0.0f, attn_factor = 0.0f;
                    std::memcpy(&freq_base,   (const int32_t *) out_q->op_params + 5, sizeof(float));
                    std::memcpy(&freq_scale,  (const int32_t *) out_q->op_params + 6, sizeof(float));
                    std::memcpy(&ext_factor,  (const int32_t *) out_q->op_params + 7, sizeof(float));
                    std::memcpy(&attn_factor, (const int32_t *) out_q->op_params + 8, sizeof(float));

                    const bool ok =
                        conv_states && s_copy_main && q_proj && k_proj && w_dw && w_grp && qk_tmp && inp_pos &&
                        out_q->ne[0] == 128 && out_k->ne[0] == 128 && out_q->ne[2] == 1 && out_k->ne[2] == 1 &&
                        out_k->ne[1] > 0 && (out_q->ne[1] % out_k->ne[1]) == 0 &&
                        conv_states->type == GGML_TYPE_F32 && s_copy_main->type == GGML_TYPE_I32 && s_copy_main->ne[0] == 1 &&
                        prev_conv->src[0] == conv_rs && qk_3d->src[0] == qk_flat &&
                        qk_pad->src[0] == prev_conv && qk_pad->src[1] == qk_3d &&
                        qk_pad->ne[1] == 3 && qk_pad->ne[2] == 1 &&
                        new_conv->src[0] == qk_pad && new_conv->view_offs == qk_pad->nb[1] &&
                        dst_conv->op == GGML_OP_VIEW && cpy_conv->src[0] == new_conv && cpy_conv->src[1] == dst_conv &&
                        ggml_is_contiguous(dst_conv) && dst_conv->type == GGML_TYPE_F32 &&
                        x_dw0->src[0] == qk_pad && x_dw0->view_offs == 0 &&
                        x_dw1->src[0] == qk_pad && x_dw1->view_offs == qk_pad->nb[1] &&
                        tr_dw->src[0] == cast_dw && cont_dw->src[0] == tr_dw &&
                        w_dw0->src[0] == cont_dw && w_dw1->src[0] == cont_dw &&
                        w_dw0->view_offs == 0 && w_dw1->view_offs == cont_dw->nb[1] &&
                        ((mul0->src[0] == x_dw0 && mul0->src[1] == w_dw0) || (mul0->src[1] == x_dw0 && mul0->src[0] == w_dw0)) &&
                        ((mul1->src[0] == x_dw1 && mul1->src[1] == w_dw1) || (mul1->src[1] == x_dw1 && mul1->src[0] == w_dw1)) &&
                        ((add_dw->src[0] == mul0 && add_dw->src[1] == mul1) || (add_dw->src[1] == mul0 && add_dw->src[0] == mul1)) &&
                        hd4->src[0] == h_dw && sl0->src[0] == hd4 && sl1->src[0] == hd4 &&
                        sl0->view_offs == 0 && sl1->view_offs == hd4->nb[2] &&
                        w0->view_offs == 0 && w1->op == GGML_OP_VIEW && w1->src[0] == w_grp && w1->view_offs == w_grp->nb[3] &&
                        mm0->src[0] == w0 && mm1->src[0] == w1 &&
                        ((add01->src[0] == mm0 && add01->src[1] == mm1) || (add01->src[1] == mm0 && add01->src[0] == mm1)) &&
                        hout->src[0] == add01 &&
                        q_4d->op == GGML_OP_RESHAPE && q_4d->src[0] == q_proj &&
                        k_4d->op == GGML_OP_RESHAPE && k_4d->src[0] == k_proj &&
                        add_qk->src[0] == q_4d && add_qk->src[1] == k_4d &&
                        sc_qk->src[0] == add_qk && s_mul == 0.5f && s_bias == 0.0f &&
                        q_res->src[0] == sc_qk && q_conv_v->src[0] == h_grp && q_conv_v->view_offs == 0 &&
                        q_conv_3d->src[0] == q_conv_v &&
                        ((add_q->src[0] == q_res && add_q->src[1] == q_conv_3d) || (add_q->src[1] == q_res && add_q->src[0] == q_conv_3d)) &&
                        q_norm->src[0] == add_q && out_q->src[0] == q_norm && out_q->src[2] == nullptr &&
                        rope_mode == GGML_ROPE_TYPE_NEOX && ext_factor == 0.0f && attn_factor == 1.0f &&
                        n_rot > 0 && n_rot <= 128 && (n_rot & 1) == 0 &&
                        perm_k->src[0] == sc_qk && cont_k->src[0] == perm_k && mean_k->src[0] == cont_k &&
                        k_res->src[0] == mean_k && k_conv_v->src[0] == h_grp &&
                        k_conv_v->view_offs == static_cast<size_t>(out_q->ne[0] * out_q->ne[1]) * sizeof(float) &&
                        k_conv_3d->src[0] == k_conv_v &&
                        ((add_k->src[0] == k_res && add_k->src[1] == k_conv_3d) || (add_k->src[1] == k_res && add_k->src[0] == k_conv_3d)) &&
                        k_norm->src[0] == add_k &&
                        ((k_mul->src[0] == k_norm && k_mul->src[1] == qk_t_3d) || (k_mul->src[1] == k_norm && k_mul->src[0] == qk_t_3d)) &&
                        out_k->src[0] == k_mul && out_k->src[1] == inp_pos && out_k->src[2] == nullptr &&
                        std::memcmp(out_k->op_params, out_q->op_params, 11 * sizeof(int32_t)) == 0 &&
                        eps_q == eps_k &&
                        w_dw->type == GGML_TYPE_F16 && ggml_is_contiguous(w_dw) && w_dw->ne[0] == 2 &&
                        w_grp->type == GGML_TYPE_F16 && ggml_is_contiguous(w_grp) && w_grp->ne[3] == 2 &&
                        q_proj->type == GGML_TYPE_F32 && ggml_is_contiguous(q_proj) &&
                        k_proj->type == GGML_TYPE_F32 && ggml_is_contiguous(k_proj) &&
                        qk_tmp->type == GGML_TYPE_F32 && ggml_is_contiguous(qk_tmp) &&
                        out_q->type == GGML_TYPE_F32 && ggml_is_contiguous(out_q) &&
                        out_k->type == GGML_TYPE_F32 && ggml_is_contiguous(out_k);
                    if (ok) {
                        uint64_t vacs=0,vasc=0,vaq=0,vak=0,vawd=0,vadb=0,vawg=0,vagb=0,vaqt=0,vap=0,vadc=0,vaoq=0,vaok=0;
                        kiln_gpu_buffer *bocs=nullptr,*bosc=nullptr,*boq=nullptr,*bok=nullptr,*bowd=nullptr,*bodb=nullptr,*bowg=nullptr,*bogb=nullptr,*boqt=nullptr,*bop=nullptr,*bodc=nullptr,*booq=nullptr,*book=nullptr;
                        bool resolved =
                            resolve_tensor_va(conv_states, vacs, bocs) && resolve_tensor_va(s_copy_main, vasc, bosc) &&
                            resolve_tensor_va(q_proj, vaq, boq) && resolve_tensor_va(k_proj, vak, bok) &&
                            resolve_tensor_va(w_dw, vawd, bowd) && resolve_tensor_va(w_grp, vawg, bowg) &&
                            resolve_tensor_va(qk_tmp, vaqt, boqt) && resolve_tensor_va(inp_pos, vap, bop) &&
                            resolve_tensor_va(dst_conv, vadc, bodc) && resolve_tensor_va(out_q, vaoq, booq) &&
                            resolve_tensor_va(out_k, vaok, book) &&
                            (!dw_bias  || resolve_tensor_va(dw_bias, vadb, bodb)) &&
                            (!grp_bias || resolve_tensor_va(grp_bias, vagb, bogb));
                        if (resolved) {
                            kiln_va_range dsts[3], srcs[10];
                            int nd = 0, ns = 0;
                            if (resolve_tensor_va_range(dst_conv, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(out_q, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(out_k, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(conv_states, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(s_copy_main, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(q_proj, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(k_proj, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(w_dw, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(w_grp, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(qk_tmp, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(inp_pos, srcs[ns])) ++ns;
                            if (dw_bias  && resolve_tensor_va_range(dw_bias, srcs[ns])) ++ns;
                            if (grp_bias && resolve_tensor_va_range(grp_bias, srcs[ns])) ++ns;
                            bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                            state->cur_barrier = need_b ? 1 : 0;
                            state->cur_issued_barrier = false;
                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                            std::chrono::steady_clock::time_point t0;
                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                            ggml_kiln::ka_zaya_cca_qk_bs1_t ka = {};
                            ka.conv_states_va = vacs;
                            ka.s_copy_va      = vasc;
                            ka.q_proj_va      = vaq;
                            ka.k_proj_va      = vak;
                            ka.w_dw_va        = vawd;
                            ka.dw_bias_va     = vadb;
                            ka.w_grp_va       = vawg;
                            ka.grp_bias_va    = vagb;
                            ka.qk_temp_va     = vaqt;
                            ka.inp_pos_va     = vap;
                            ka.dst_conv_va    = vadc;
                            ka.out_q_va       = vaoq;
                            ka.out_k_va       = vaok;
                            ka.cs_nb1         = static_cast<uint32_t>(conv_states->nb[1]);
                            ka.w_nb1          = static_cast<uint32_t>(w_grp->nb[1]);
                            ka.w_nb2          = static_cast<uint32_t>(w_grp->nb[2]);
                            ka.w_nb3          = static_cast<uint32_t>(w_grp->nb[3]);
                            ka.n_head_q       = static_cast<uint32_t>(out_q->ne[1]);
                            ka.n_head_kv      = static_cast<uint32_t>(out_k->ne[1]);
                            ka.n_kv_grp       = static_cast<uint32_t>(out_q->ne[1] / out_k->ne[1]);
                            ka.n_rot          = static_cast<uint32_t>(n_rot);
                            ka.eps            = eps_q;
                            ka.log2_theta_sc  = std::log2(std::pow(freq_base, -2.0f / static_cast<float>(n_rot)));
                            ka.freq_scale     = freq_scale;
                            ka.has_biases     = (dw_bias ? 1u : 0u) | (grp_bias ? 2u : 0u);
                            kiln_gpu_buffer * bufs[13] = { bocs, bosc, boq, bok, bowd, bowg, boqt, bop, bodc, booq, book, nullptr, nullptr };
                            uint32_t nbufs = 11u;
                            if (bodb) bufs[nbufs++] = bodb;
                            if (bogb) bufs[nbufs++] = bogb;
                            int rc = launch_async_locked(state, state->kernels.zaya_cca_qk_bs1_hd128,
                                                         256u, ka.n_head_q + ka.n_head_kv, 1u,
                                                         &ka, bufs, nbufs, 4);
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                            if (profile_ops) {
                                (void) kiln_gpu_flush(state->gpu);
                                ensure_idle_locked(state);
                                state->prof_op_ns[GGML_OP_ROPE] += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                            }
                            if (collect_stats || profile_ops) {
                                state->prof_op_nodes[GGML_OP_ROPE]++;
                                state->prof_op_launches[GGML_OP_ROPE] += (state->prof_launches - lb);
                                state->prof_op_barriers[GGML_OP_ROPE] += (state->prof_barriers - bb);
                            }
                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                            for (int di = 0; di < nd; ++di) record_dirty_range_locked(state, dsts[di]);
                            for (int si = 0; si < ns; ++si) state->read_ranges.push_back(srcs[si]);
                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                            i += 51;
                            continue;
                        }
                    }
                }
            }

            // Pattern 0C: Fused bs=1 ZAYA CCA Delayed-V (8 nodes -> 1 kernel!)
            if (node->op == GGML_OP_GET_ROWS && i + 7 < cgraph->n_nodes &&
                cgraph->nodes[i + 4]->op == GGML_OP_CPY &&
                cgraph->nodes[i + 6]->op == GGML_OP_RESHAPE &&
                cgraph->nodes[i + 7]->op == GGML_OP_CONCAT) {
                const int idxs4[4] = { i + 0, i + 4, i + 6, i + 7 };
                static const ggml_op ops4[4] = {
                    GGML_OP_GET_ROWS, GGML_OP_CPY, GGML_OP_RESHAPE, GGML_OP_CONCAT,
                };
                const int outs2[2] = { i + 4, i + 7 };
                if (ggml_can_fuse_subgraph_ext(cgraph, idxs4, 4, ops4, outs2, 2)) {
                    const ggml_tensor * v_rs     = cgraph->nodes[i + 0];
                    const ggml_tensor * v_del_3d = cgraph->nodes[i + 1];
                    const ggml_tensor * v_last   = cgraph->nodes[i + 2];
                    ggml_tensor       * v_dst    = cgraph->nodes[i + 3];
                    const ggml_tensor * cpy_v    = cgraph->nodes[i + 4];
                    const ggml_tensor * v_cur_3d = cgraph->nodes[i + 5];
                    const ggml_tensor * v_prev   = cgraph->nodes[i + 6];
                    ggml_tensor       * v_full   = cgraph->nodes[i + 7];
                    const int32_t concat_dim = ggml_get_op_params_i32(v_full, 0);
                    const ggml_tensor * v_states    = v_rs->src[0];
                    const ggml_tensor * s_copy_main = v_rs->src[1];
                    const ggml_tensor * v_cur       = v_cur_3d->src[0];
                    const ggml_tensor * v_del       = v_del_3d->src[0];
                    const bool ok =
                        v_states && s_copy_main && v_cur && v_del &&
                        v_del_3d->op == GGML_OP_RESHAPE && v_last->op == GGML_OP_VIEW &&
                        v_dst->op == GGML_OP_VIEW && v_cur_3d->op == GGML_OP_RESHAPE &&
                        v_last->src[0] == v_del_3d && v_last->view_offs == 0 &&
                        cpy_v->src[0] == v_last && cpy_v->src[1] == v_dst &&
                        v_prev->src[0] == v_rs &&
                        v_full->src[0] == v_cur_3d && v_full->src[1] == v_prev && concat_dim == 0 &&
                        v_states->type == GGML_TYPE_F32 && s_copy_main->type == GGML_TYPE_I32 && s_copy_main->ne[0] == 1 &&
                        v_cur->type == GGML_TYPE_F32 && v_del->type == GGML_TYPE_F32 &&
                        v_dst->type == GGML_TYPE_F32 && v_full->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(v_cur) && ggml_is_contiguous(v_del) &&
                        ggml_is_contiguous(v_dst) && ggml_is_contiguous(v_full) &&
                        v_cur->ne[1] == 1 && v_del->ne[1] == 1 && v_cur->ne[0] == v_del->ne[0];
                    if (ok) {
                        uint64_t vavs=0,vasc=0,vavc=0,vavd=0,vadst=0,vafull=0;
                        kiln_gpu_buffer *bovs=nullptr,*bosc=nullptr,*bovc=nullptr,*bovd=nullptr,*bodst=nullptr,*bofull=nullptr;
                        if (resolve_tensor_va(v_states, vavs, bovs) && resolve_tensor_va(s_copy_main, vasc, bosc) &&
                            resolve_tensor_va(v_cur, vavc, bovc) && resolve_tensor_va(v_del, vavd, bovd) &&
                            resolve_tensor_va(v_dst, vadst, bodst) && resolve_tensor_va(v_full, vafull, bofull)) {
                            kiln_va_range dsts[2], srcs[4];
                            int nd = 0, ns = 0;
                            if (resolve_tensor_va_range(v_dst, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(v_full, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(v_states, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(s_copy_main, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(v_cur, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(v_del, srcs[ns])) ++ns;
                            bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                            state->cur_barrier = need_b ? 1 : 0;
                            state->cur_issued_barrier = false;
                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                            std::chrono::steady_clock::time_point t0;
                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                            ggml_kiln::ka_zaya_cca_v_bs1_t ka = {};
                            ka.v_states_va = vavs;
                            ka.s_copy_va   = vasc;
                            ka.v_cur_va    = vavc;
                            ka.v_del_va    = vavd;
                            ka.v_dst_va    = vadst;
                            ka.v_full_va   = vafull;
                            ka.v_half      = static_cast<uint32_t>(v_cur->ne[0]);
                            ka.vs_nb1      = static_cast<uint32_t>(v_states->nb[1]);
                            kiln_gpu_buffer * bufs[6] = { bovs, bosc, bovc, bovd, bodst, bofull };
                            int rc = launch_async_locked(state, state->kernels.zaya_cca_v_bs1_f32,
                                                         64u, div_ceil_u32(ka.v_half, 64u), 1u,
                                                         &ka, bufs, 6u, 4);
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                            if (profile_ops) {
                                (void) kiln_gpu_flush(state->gpu);
                                ensure_idle_locked(state);
                                state->prof_op_ns[GGML_OP_CONCAT] += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                            }
                            if (collect_stats || profile_ops) {
                                state->prof_op_nodes[GGML_OP_CONCAT]++;
                                state->prof_op_launches[GGML_OP_CONCAT] += (state->prof_launches - lb);
                                state->prof_op_barriers[GGML_OP_CONCAT] += (state->prof_barriers - bb);
                            }
                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                            for (int di = 0; di < nd; ++di) record_dirty_range_locked(state, dsts[di]);
                            for (int si = 0; si < ns; ++si) state->read_ranges.push_back(srcs[si]);
                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                            i += 7;
                            continue;
                        }
                    }
                }
            }

            // Patterns 0D & 0E: Fused bs=1 FLUTE4B(+SVDQ+CSR+bias) + Super-Expert Q8_0 MoE Mega-Kernels (n_used 1..32)!
            //   0D:     FLUTE[+CSR][+bias][+SE](up) + FLUTE[+CSR][+bias][+SE](gate) + GLU(SWIGLU) -> 1-2 kernels!
            //   0E:     FLUTE[+CSR][+bias][+SE](down) + MUL(weights) + RESHAPE + ZayaResScale(5 ops) -> 1-2 kernels!
            //   0E-moe: FLUTE[+CSR][+bias][+SE](down) (plain MoE output, e.g. Qwen4) -> 1-2 kernels!
            if (node->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID &&
                node->ne[1] >= 1 && node->ne[1] <= 32 && node->ne[2] == 1 && node->ne[3] == 1) {
                struct flute_se_blk {
                    const ggml_tensor * base   = nullptr;
                    const ggml_tensor * csr    = nullptr;
                    const ggml_tensor * bias   = nullptr;
                    const ggml_tensor * se_ids = nullptr;
                    const ggml_tensor * se_w   = nullptr;
                    ggml_tensor       * out    = nullptr;
                    int                 idxs[18];
                    ggml_op             ops[18];
                    int                 n_idxs = 0;
                    int                 next_i = 0;
                };
                auto parse_flute_se_blk = [&](int b, flute_se_blk & blk) -> bool {
                    if (b >= cgraph->n_nodes || cgraph->nodes[b]->op != GGML_OP_FLUTE_LUT_MUL_MAT_ID) return false;
                    ggml_tensor * fl = cgraph->nodes[b];
                    if (fl->ne[1] < 1 || fl->ne[1] > 32 || fl->ne[2] != 1 || fl->ne[3] != 1) return false;
                    const ggml_tensor * fl_ids = fl->src[4];
                    if (!fl_ids || fl_ids->type != GGML_TYPE_I32 || fl_ids->nb[0] != sizeof(int32_t)) return false;
                    const int32_t * op_p = reinterpret_cast<const int32_t *>(fl->op_params);
                    const uint32_t bits = static_cast<uint32_t>(op_p[0]);
                    const uint32_t group_size = static_cast<uint32_t>(op_p[1]);
                    const uint32_t rank = static_cast<uint32_t>(op_p[2]);
                    if (bits != 4u || group_size < 32u || (group_size & (group_size - 1u)) != 0u || rank > 64u) return false;
                    const ggml_tensor * x = fl->src[3];
                    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) return false;
                    const uint32_t d_in = static_cast<uint32_t>(x->ne[0]);
                    // FLUTE4 SE mega-kernels hold the 16-entry LUT in lanes 0..15 via ds_bpermute_b32,
                    // so every 128-word loop tile must keep at least 16 lanes (64 words = 512 elems) active.
                    if (d_in < 512u || (d_in % 512u) != 0u) return false;
                    blk = {};
                    blk.base = fl;
                    blk.idxs[0] = b; blk.ops[0] = GGML_OP_FLUTE_LUT_MUL_MAT_ID; blk.n_idxs = 1;
                    ggml_tensor * y_cur = fl;
                    int p = b + 1;
                    // Optional SpQR CSR: SPARSE_CSR_MUL_MAT_ID + ADD
                    if (p + 1 < cgraph->n_nodes &&
                        cgraph->nodes[p]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                        cgraph->nodes[p + 1]->op == GGML_OP_ADD) {
                        const ggml_tensor * csr = cgraph->nodes[p];
                        ggml_tensor       * add = cgraph->nodes[p + 1];
                        if (csr->src[3] == fl->src[3] && csr->src[4] == fl->src[4] &&
                            csr->src[2] && (csr->src[2]->type == GGML_TYPE_F16 || csr->src[2]->type == GGML_TYPE_F32) &&
                            ((add->src[0] == y_cur && add->src[1] == csr) ||
                             (add->src[1] == y_cur && add->src[0] == csr))) {
                            blk.csr = csr;
                            blk.idxs[blk.n_idxs] = p;     blk.ops[blk.n_idxs] = GGML_OP_SPARSE_CSR_MUL_MAT_ID; ++blk.n_idxs;
                            blk.idxs[blk.n_idxs] = p + 1; blk.ops[blk.n_idxs] = GGML_OP_ADD;                   ++blk.n_idxs;
                            y_cur = add;
                            p += 2;
                        }
                    }
                    // Optional lb.bias: [CONT +] RESHAPE + GET_ROWS + RESHAPE + ADD
                    if (p + 3 < cgraph->n_nodes &&
                        cgraph->nodes[p]->op     == GGML_OP_RESHAPE &&
                        cgraph->nodes[p + 1]->op == GGML_OP_GET_ROWS &&
                        cgraph->nodes[p + 2]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[p + 3]->op == GGML_OP_ADD) {
                        const ggml_tensor * ids_flat = cgraph->nodes[p];
                        const ggml_tensor * bias_sel = cgraph->nodes[p + 1];
                        const ggml_tensor * bias_3d  = cgraph->nodes[p + 2];
                        ggml_tensor       * add      = cgraph->nodes[p + 3];
                        const ggml_tensor * b_t      = bias_sel->src[0];
                        if (ids_flat->src[0] == fl->src[4] && bias_sel->src[1] == ids_flat &&
                            bias_3d->src[0] == bias_sel && b_t && b_t->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(b_t) && b_t->ne[0] == fl->ne[0] &&
                            ((add->src[0] == y_cur && add->src[1] == bias_3d) ||
                             (add->src[1] == y_cur && add->src[0] == bias_3d))) {
                            blk.bias = b_t;
                            blk.idxs[blk.n_idxs] = p + 1; blk.ops[blk.n_idxs] = GGML_OP_GET_ROWS; ++blk.n_idxs;
                            blk.idxs[blk.n_idxs] = p + 2; blk.ops[blk.n_idxs] = GGML_OP_RESHAPE;  ++blk.n_idxs;
                            blk.idxs[blk.n_idxs] = p + 3; blk.ops[blk.n_idxs] = GGML_OP_ADD;      ++blk.n_idxs;
                            y_cur = add;
                            p += 4;
                        }
                    } else if (p + 4 < cgraph->n_nodes &&
                               cgraph->nodes[p]->op     == GGML_OP_CONT &&
                               cgraph->nodes[p + 1]->op == GGML_OP_RESHAPE &&
                               cgraph->nodes[p + 2]->op == GGML_OP_GET_ROWS &&
                               cgraph->nodes[p + 3]->op == GGML_OP_RESHAPE &&
                               cgraph->nodes[p + 4]->op == GGML_OP_ADD) {
                        const ggml_tensor * ids_c    = cgraph->nodes[p];
                        const ggml_tensor * ids_flat = cgraph->nodes[p + 1];
                        const ggml_tensor * bias_sel = cgraph->nodes[p + 2];
                        const ggml_tensor * bias_3d  = cgraph->nodes[p + 3];
                        ggml_tensor       * add      = cgraph->nodes[p + 4];
                        const ggml_tensor * b_t      = bias_sel->src[0];
                        if (ids_c->src[0] == fl->src[4] && ids_flat->src[0] == ids_c &&
                            bias_sel->src[1] == ids_flat && bias_3d->src[0] == bias_sel &&
                            b_t && b_t->type == GGML_TYPE_F32 && ggml_is_contiguous(b_t) &&
                            b_t->ne[0] == fl->ne[0] &&
                            ((add->src[0] == y_cur && add->src[1] == bias_3d) ||
                             (add->src[1] == y_cur && add->src[0] == bias_3d))) {
                            blk.bias = b_t;
                            blk.idxs[blk.n_idxs] = p + 0; blk.ops[blk.n_idxs] = GGML_OP_CONT;     ++blk.n_idxs;
                            blk.idxs[blk.n_idxs] = p + 1; blk.ops[blk.n_idxs] = GGML_OP_RESHAPE;  ++blk.n_idxs;
                            blk.idxs[blk.n_idxs] = p + 2; blk.ops[blk.n_idxs] = GGML_OP_GET_ROWS; ++blk.n_idxs;
                            blk.idxs[blk.n_idxs] = p + 3; blk.ops[blk.n_idxs] = GGML_OP_RESHAPE;  ++blk.n_idxs;
                            blk.idxs[blk.n_idxs] = p + 4; blk.ops[blk.n_idxs] = GGML_OP_ADD;      ++blk.n_idxs;
                            y_cur = add;
                            p += 5;
                        }
                    }
                    // Optional Super-Expert Q8_0 blend (7 nodes)
                    if (p + 6 < cgraph->n_nodes &&
                        cgraph->nodes[p + 0]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                        cgraph->nodes[p + 1]->op == GGML_OP_MUL_MAT_ID &&
                        cgraph->nodes[p + 2]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                        cgraph->nodes[p + 3]->op == GGML_OP_MUL &&
                        cgraph->nodes[p + 4]->op == GGML_OP_SCALE &&
                        cgraph->nodes[p + 5]->op == GGML_OP_MUL &&
                        cgraph->nodes[p + 6]->op == GGML_OP_ADD) {
                        const ggml_tensor * se_slot  = cgraph->nodes[p + 0];
                        const ggml_tensor * y_se     = cgraph->nodes[p + 1];
                        const ggml_tensor * se_mask  = cgraph->nodes[p + 2];
                        const ggml_tensor * m_se     = cgraph->nodes[p + 3];
                        const ggml_tensor * inv_mask = cgraph->nodes[p + 4];
                        const ggml_tensor * m_low    = cgraph->nodes[p + 5];
                        ggml_tensor       * out_se   = cgraph->nodes[p + 6];
                        const int32_t m0 = ggml_get_op_params_i32(se_slot, 0);
                        const int32_t m1 = ggml_get_op_params_i32(se_mask, 0);
                        const float   sc = ggml_get_op_params_f32(inv_mask, 0);
                        const float   sb = ggml_get_op_params_f32(inv_mask, 1);
                        if (m0 == 0 && m1 == 1 && sc == -1.0f && sb == 1.0f &&
                            se_slot->src[0] == fl->src[4] && se_mask->src[0] == fl->src[4] &&
                            se_mask->src[1] == se_slot->src[1] &&
                            y_se->src[0] && y_se->src[0]->type == GGML_TYPE_Q8_0 &&
                            y_se->src[1] == fl->src[3] && y_se->src[2] == se_slot &&
                            inv_mask->src[0] == se_mask &&
                            ((m_se->src[0] == y_se && m_se->src[1] == se_mask) || (m_se->src[1] == y_se && m_se->src[0] == se_mask)) &&
                            ((m_low->src[0] == y_cur && m_low->src[1] == inv_mask) || (m_low->src[1] == y_cur && m_low->src[0] == inv_mask)) &&
                            ((out_se->src[0] == m_se && out_se->src[1] == m_low) || (out_se->src[1] == m_se && out_se->src[0] == m_low))) {
                            blk.se_ids = se_slot->src[1];
                            blk.se_w   = y_se->src[0];
                            for (int q = 0; q < 7; ++q) {
                                blk.idxs[blk.n_idxs] = p + q;
                                blk.ops [blk.n_idxs] = cgraph->nodes[p + q]->op;
                                ++blk.n_idxs;
                            }
                            y_cur = out_se;
                            p += 7;
                        }
                    }
                    blk.out    = y_cur;
                    blk.next_i = p;
                    return true;
                };

                auto ensure_z_bo = [&](size_t z_bytes) -> bool {
                    if (state->svdq_z_bo && state->svdq_z_sz >= z_bytes) return true;
                    ensure_idle_locked(state);
                    clear_captured_graphs_locked(state);
                    if (state->svdq_z_bo) {
                        kiln_gpu_buffer_free(state->svdq_z_bo);
                        state->svdq_z_bo = nullptr;
                        state->svdq_z_sz = 0;
                    }
                    if (kiln_gpu_buffer_alloc(state->gpu, z_bytes, KILN_GPU_HEAP_GTT, &state->svdq_z_bo) != 0) {
                        return false;
                    }
                    state->svdq_z_sz = z_bytes;
                    return true;
                };

                flute_se_blk fb0, fb1;
                if (parse_flute_se_blk(i, fb0)) {
                    // Pattern 0D: FLUTE[+CSR][+bias][+SE](up) + FLUTE[+CSR][+bias][+SE](gate) + GLU(SWIGLU)
                    if (parse_flute_se_blk(fb0.next_i, fb1) &&
                        fb1.next_i < cgraph->n_nodes &&
                        cgraph->nodes[fb1.next_i]->op == GGML_OP_GLU) {
                        ggml_tensor * glu = cgraph->nodes[fb1.next_i];
                        if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                            glu->src[1] != nullptr && ggml_get_op_params_i32(glu, 1) == 0 &&
                            glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu)) {
                            const bool b0_is_up   = (glu->src[0] == fb1.out && glu->src[1] == fb0.out);
                            const bool b0_is_gate = (glu->src[0] == fb0.out && glu->src[1] == fb1.out);
                            if (b0_is_up || b0_is_gate) {
                                int idxs[40];
                                ggml_op ops[40];
                                int n_all = 0;
                                for (int q = 0; q < fb0.n_idxs; ++q) { idxs[n_all] = fb0.idxs[q]; ops[n_all] = fb0.ops[q]; ++n_all; }
                                for (int q = 0; q < fb1.n_idxs; ++q) { idxs[n_all] = fb1.idxs[q]; ops[n_all] = fb1.ops[q]; ++n_all; }
                                idxs[n_all] = fb1.next_i; ops[n_all] = GGML_OP_GLU; ++n_all;
                                const int out_idx = fb1.next_i;
                                if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_all, ops, &out_idx, 1)) {
                                    const flute_se_blk & up_b = b0_is_up ? fb0 : fb1;
                                    const flute_se_blk & gt_b = b0_is_up ? fb1 : fb0;
                                    const ggml_tensor * ufl = up_b.base;
                                    const ggml_tensor * gfl = gt_b.base;
                                    const int32_t * up_p = reinterpret_cast<const int32_t *>(ufl->op_params);
                                    const int32_t * gt_p = reinterpret_cast<const int32_t *>(gfl->op_params);
                                    const uint32_t group_size = static_cast<uint32_t>(up_p[1]);
                                    const uint32_t rank       = static_cast<uint32_t>(up_p[2]);
                                    const bool has_svdq = (rank > 0u && ufl->src[5] && ufl->src[6] && gfl->src[5] && gfl->src[6]);
                                    const bool has_se   = (up_b.se_ids != nullptr && up_b.se_w != nullptr &&
                                                           gt_b.se_ids == up_b.se_ids && gt_b.se_w != nullptr);
                                    const uint32_t n_used = static_cast<uint32_t>(ufl->ne[1]);
                                    const bool shapes_ok =
                                        ufl->src[3] == gfl->src[3] && ufl->src[4] == gfl->src[4] &&
                                        ufl->src[3]->ne[1] == 1 &&
                                        ufl->ne[1] == gfl->ne[1] && ufl->ne[1] == glu->ne[1] &&
                                        up_p[1] == gt_p[1] && up_p[2] == gt_p[2] &&
                                        ufl->ne[0] == gfl->ne[0] && ufl->ne[0] == glu->ne[0] &&
                                        ufl->src[0]->ne[2] == gfl->src[0]->ne[2] &&
                                        ufl->src[0]->nb[1] == gfl->src[0]->nb[1] && ufl->src[0]->nb[2] == gfl->src[0]->nb[2] &&
                                        ufl->src[1]->nb[1] == gfl->src[1]->nb[1] && ufl->src[1]->nb[2] == gfl->src[1]->nb[2] &&
                                        (up_b.se_ids == nullptr) == (gt_b.se_ids == nullptr) &&
                                        (!has_svdq || (ufl->src[5]->nb[1] == gfl->src[5]->nb[1] && ufl->src[5]->nb[2] == gfl->src[5]->nb[2] &&
                                                       ufl->src[6]->nb[1] == gfl->src[6]->nb[1] && ufl->src[6]->nb[2] == gfl->src[6]->nb[2])) &&
                                        (!has_se   || (up_b.se_w->nb[1] == gt_b.se_w->nb[1] && up_b.se_w->nb[2] == gt_b.se_w->nb[2])) &&
                                        glu->data != ufl->src[3]->data;
                                    if (shapes_ok && (!has_svdq || ensure_z_bo(std::max<size_t>(4096u, static_cast<size_t>(n_used) * 512u)))) {
                                        uint64_t vax=0, vaids=0, vasei=0, vad=0;
                                        uint64_t vaup=0, vaus=0, vaul=0, vaul1=0, vaul2=0, vause=0;
                                        uint64_t vagp=0, vags=0, vagl=0, vagl1=0, vagl2=0, vagse=0;
                                        uint64_t vaurp=0, vauci=0, vaucv=0, vaub=0, vagrp=0, vagci=0, vagcv=0, vagb=0;
                                        kiln_gpu_buffer *box=nullptr,*boids=nullptr,*bosei=nullptr,*bod=nullptr;
                                        kiln_gpu_buffer *boup=nullptr,*bous=nullptr,*boul=nullptr,*boul1=nullptr,*boul2=nullptr,*bouse=nullptr;
                                        kiln_gpu_buffer *bogp=nullptr,*bogs=nullptr,*bogl=nullptr,*bogl1=nullptr,*bogl2=nullptr,*bogse=nullptr;
                                        kiln_gpu_buffer *bourp=nullptr,*bouci=nullptr,*boucv=nullptr,*boub=nullptr;
                                        kiln_gpu_buffer *bogrp=nullptr,*bogci=nullptr,*bogcv=nullptr,*bogb=nullptr;
                                        bool ok_va =
                                            resolve_tensor_va(ufl->src[3], vax, box) && resolve_tensor_va(ufl->src[4], vaids, boids) &&
                                            resolve_tensor_va(glu, vad, bod) &&
                                            resolve_tensor_va(ufl->src[0], vaup, boup) && resolve_tensor_va(ufl->src[1], vaus, bous) &&
                                            resolve_tensor_va(ufl->src[2], vaul, boul) &&
                                            resolve_tensor_va(gfl->src[0], vagp, bogp) && resolve_tensor_va(gfl->src[1], vags, bogs) &&
                                            resolve_tensor_va(gfl->src[2], vagl, bogl) &&
                                            (!has_svdq || (resolve_tensor_va(ufl->src[5], vaul1, boul1) && resolve_tensor_va(ufl->src[6], vaul2, boul2) &&
                                                           resolve_tensor_va(gfl->src[5], vagl1, bogl1) && resolve_tensor_va(gfl->src[6], vagl2, bogl2))) &&
                                            (!has_se   || (resolve_tensor_va(up_b.se_ids, vasei, bosei) &&
                                                           resolve_tensor_va(up_b.se_w, vause, bouse) && resolve_tensor_va(gt_b.se_w, vagse, bogse))) &&
                                            (!up_b.csr  || (resolve_tensor_va(up_b.csr->src[0], vaurp, bourp) &&
                                                            resolve_tensor_va(up_b.csr->src[1], vauci, bouci) &&
                                                            resolve_tensor_va(up_b.csr->src[2], vaucv, boucv))) &&
                                            (!gt_b.csr  || (resolve_tensor_va(gt_b.csr->src[0], vagrp, bogrp) &&
                                                            resolve_tensor_va(gt_b.csr->src[1], vagci, bogci) &&
                                                            resolve_tensor_va(gt_b.csr->src[2], vagcv, bogcv))) &&
                                            (!up_b.bias || resolve_tensor_va(up_b.bias, vaub, boub)) &&
                                            (!gt_b.bias || resolve_tensor_va(gt_b.bias, vagb, bogb));
                                        if (ok_va) {
                                            kiln_va_range dsts[1], srcs[4];
                                            int nd = 0, ns = 0;
                                            if (resolve_tensor_va_range(glu, dsts[nd])) ++nd;
                                            if (resolve_tensor_va_range(ufl->src[3], srcs[ns])) ++ns;
                                            if (resolve_tensor_va_range(ufl->src[4], srcs[ns])) ++ns;
                                            // Optional skip-expert weight peek: if Pattern 0E immediately follows and
                                            // `glu` has no external consumer other than `down` (and optional keepalive VIEW),
                                            // pass `weights_va` so skip-expert (w == 0.0f) skips gate+up+SVDQ completely!
                                            uint64_t vaw_skip = 0;
                                            kiln_gpu_buffer * bow_skip = nullptr;
                                            if (n_used == 1u) {
                                                int p_dn = fb1.next_i + 1;
                                                while (p_dn < cgraph->n_nodes && cgraph->nodes[p_dn]->op == GGML_OP_VIEW) ++p_dn;
                                                flute_se_blk fb_dn;
                                                if (parse_flute_se_blk(p_dn, fb_dn) &&
                                                    fb_dn.base->src[3] == glu &&
                                                    fb_dn.base->src[4] == ufl->src[4] &&
                                                    fb_dn.next_i < cgraph->n_nodes &&
                                                    cgraph->nodes[fb_dn.next_i]->op == GGML_OP_MUL) {
                                                    const ggml_tensor * mul_w = cgraph->nodes[fb_dn.next_i];
                                                    const ggml_tensor * wt = (mul_w->src[0] == fb_dn.out) ? mul_w->src[1]
                                                                           : (mul_w->src[1] == fb_dn.out ? mul_w->src[0] : nullptr);
                                                    if (wt && wt->type == GGML_TYPE_F32 && ggml_nelements(wt) == 1) {
                                                        bool only_dn = true;
                                                        for (int m = fb_dn.next_i; m < cgraph->n_nodes && only_dn; ++m) {
                                                            const ggml_tensor * mn = cgraph->nodes[m];
                                                            if (mn->op == GGML_OP_VIEW) continue;
                                                            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                                                if (mn->src[s] == glu) { only_dn = false; break; }
                                                            }
                                                        }
                                                        if (only_dn) {
                                                            uint64_t vt = 0;
                                                            kiln_gpu_buffer * bt = nullptr;
                                                            if (resolve_tensor_va(wt, vt, bt)) {
                                                                vaw_skip = vt;
                                                                bow_skip = bt;
                                                                if (resolve_tensor_va_range(wt, srcs[ns])) ++ns;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                                            state->cur_barrier = need_b ? 1 : 0;
                                            state->cur_issued_barrier = false;
                                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                                            std::chrono::steady_clock::time_point t0;
                                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                                            const uint32_t d_in     = static_cast<uint32_t>(ufl->src[3]->ne[0]);
                                            const uint32_t d_out    = static_cast<uint32_t>(glu->ne[0]);
                                            const uint32_t n_expert = static_cast<uint32_t>(ufl->src[0]->ne[2]);
                                            const uint32_t n_se     = has_se ? static_cast<uint32_t>(up_b.se_ids->ne[0]) : 0u;
                                            uint64_t vaz_up = 0, vaz_gt = 0;
                                            kiln_gpu_buffer * boz = nullptr;
                                            if (has_svdq) {
                                                boz    = state->svdq_z_bo;
                                                vaz_up = kiln_gpu_buffer_address(boz);
                                                vaz_gt = vaz_up + static_cast<uint64_t>(n_used) * 256u;
                                                ggml_kiln::ka_zaya_svdq_l2_se_t l2k = {};
                                                l2k.x_va      = vax;
                                                l2k.l2a_va    = vaul2;
                                                l2k.l2b_va    = vagl2;
                                                l2k.ids_va    = vaids;
                                                l2k.se_ids_va = vasei;
                                                l2k.w_va      = vaw_skip;
                                                l2k.za_va     = vaz_up;
                                                l2k.zb_va     = vaz_gt;
                                                l2k.d_in      = d_in;
                                                l2k.rank      = rank;
                                                l2k.n_expert  = n_expert;
                                                l2k.n_se      = n_se;
                                                l2k.l2_nb1    = static_cast<uint32_t>(ufl->src[6]->nb[1]);
                                                l2k.l2_nb2    = static_cast<uint32_t>(ufl->src[6]->nb[2]);
                                                l2k.x_nb1     = 0u;
                                                kiln_gpu_buffer * l2b[7] = { box, boul2, bogl2, boids, boz, bosei, bow_skip };
                                                uint32_t nl2b = 5u;
                                                if (has_se)   l2b[nl2b++] = bosei;
                                                if (bow_skip) l2b[nl2b++] = bow_skip;
                                                int rc_l2 = launch_async_locked(state, state->kernels.zaya_svdquant_l2_se_f32,
                                                                                128u, rank, 2u, &l2k, l2b, nl2b, 4, n_used);
                                                if (rc_l2 != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                            }
                                            uint32_t wpg_shift = 0u;
                                            while ((1u << wpg_shift) < (group_size / 8u)) ++wpg_shift;
                                            ggml_kiln::ka_zaya_flute_se_gu_t ka = {};
                                            ka.x_va       = vax;
                                            ka.ids_va     = vaids;
                                            ka.se_ids_va  = vasei;
                                            ka.dst_va     = vad;
                                            ka.up_p_va    = vaup;
                                            ka.up_s_va    = vaus;
                                            ka.up_lut_va  = vaul;
                                            ka.up_l1_va   = vaul1;
                                            ka.up_z_va    = vaz_up;
                                            ka.up_se_va   = vause;
                                            ka.gt_p_va    = vagp;
                                            ka.gt_s_va    = vags;
                                            ka.gt_lut_va  = vagl;
                                            ka.gt_l1_va   = vagl1;
                                            ka.gt_z_va    = vaz_gt;
                                            ka.gt_se_va   = vagse;
                                            ka.d_out      = d_out;
                                            ka.n_words    = d_in / 8u;
                                            ka.wpg_shift  = wpg_shift;
                                            ka.rank       = has_svdq ? rank : 0u;
                                            ka.n_expert   = n_expert;
                                            ka.n_se       = n_se;
                                            ka.p_nb1      = static_cast<uint32_t>(ufl->src[0]->nb[1]);
                                            ka.p_nb2      = static_cast<uint32_t>(ufl->src[0]->nb[2]);
                                            ka.s_nb1      = static_cast<uint32_t>(ufl->src[1]->nb[1]);
                                            ka.s_nb2      = static_cast<uint32_t>(ufl->src[1]->nb[2]);
                                            ka.l1_nb1     = has_svdq ? static_cast<uint32_t>(ufl->src[5]->nb[1]) : 0u;
                                            ka.l1_nb2     = has_svdq ? static_cast<uint32_t>(ufl->src[5]->nb[2]) : 0u;
                                            ka.se_nb1     = has_se ? static_cast<uint32_t>(up_b.se_w->nb[1]) : 0u;
                                            ka.se_nb2     = has_se ? static_cast<uint32_t>(up_b.se_w->nb[2]) : 0u;
                                            ka.flags      = (up_b.csr  ? 1u : 0u) | (gt_b.csr  ? 2u : 0u) |
                                                            ((up_b.csr && up_b.csr->src[2]->type == GGML_TYPE_F16) ? 4u : 0u) |
                                                            ((gt_b.csr && gt_b.csr->src[2]->type == GGML_TYPE_F16) ? 8u : 0u) |
                                                            (up_b.bias ? 16u : 0u) | (gt_b.bias ? 32u : 0u);
                                            ka.up_rp_va   = vaurp;
                                            ka.up_ci_va   = vauci;
                                            ka.up_cv_va   = vaucv;
                                            ka.up_bias_va = vaub;
                                            ka.gt_rp_va   = vagrp;
                                            ka.gt_ci_va   = vagci;
                                            ka.gt_cv_va   = vagcv;
                                            ka.gt_bias_va = vagb;
                                            ka.w_va       = vaw_skip;
                                            kiln_gpu_buffer * bufs[25] = { box, boids, bod, boup, bous, boul, bogp, bogs, bogl };
                                            uint32_t nb = 9u;
                                            if (has_svdq)  { bufs[nb++] = boul1; bufs[nb++] = bogl1; bufs[nb++] = boz; }
                                            if (has_se)    { bufs[nb++] = bosei; bufs[nb++] = bouse; bufs[nb++] = bogse; }
                                            if (up_b.csr)  { bufs[nb++] = bourp; bufs[nb++] = bouci; bufs[nb++] = boucv; }
                                            if (gt_b.csr)  { bufs[nb++] = bogrp; bufs[nb++] = bogci; bufs[nb++] = bogcv; }
                                            if (up_b.bias) { bufs[nb++] = boub; }
                                            if (gt_b.bias) { bufs[nb++] = bogb; }
                                            if (bow_skip)  { bufs[nb++] = bow_skip; }
                                            int rc = launch_async_locked(state, state->kernels.zaya_flute_se_gu_bs1,
                                                                         128u, div_ceil_u32(d_out, 8u), n_used,
                                                                         &ka, bufs, nb, has_svdq ? 2 : 4);
                                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                            if (profile_ops) {
                                                (void) kiln_gpu_flush(state->gpu);
                                                ensure_idle_locked(state);
                                                state->prof_op_ns[GGML_OP_FLUTE_LUT_MUL_MAT_ID] += static_cast<uint64_t>(
                                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                                            }
                                            if (collect_stats || profile_ops) {
                                                state->prof_op_nodes[GGML_OP_FLUTE_LUT_MUL_MAT_ID]++;
                                                state->prof_op_launches[GGML_OP_FLUTE_LUT_MUL_MAT_ID] += (state->prof_launches - lb);
                                                state->prof_op_barriers[GGML_OP_FLUTE_LUT_MUL_MAT_ID] += (state->prof_barriers - bb);
                                            }
                                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                                            for (int di = 0; di < nd; ++di) record_dirty_range_locked(state, dsts[di]);
                                            for (int si = 0; si < ns; ++si) state->read_ranges.push_back(srcs[si]);
                                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                                            i = fb1.next_i;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Pattern 0E: FLUTE[+CSR][+bias][+SE](down) + MUL(weights) + RESHAPE + ZayaResScale(5 ops)
                    if (fb0.base->ne[1] == 1 && fb0.next_i + 6 < cgraph->n_nodes &&
                        cgraph->nodes[fb0.next_i + 0]->op == GGML_OP_MUL &&
                        cgraph->nodes[fb0.next_i + 1]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[fb0.next_i + 2]->op == GGML_OP_ADD &&
                        cgraph->nodes[fb0.next_i + 3]->op == GGML_OP_MUL &&
                        cgraph->nodes[fb0.next_i + 4]->op == GGML_OP_ADD &&
                        cgraph->nodes[fb0.next_i + 5]->op == GGML_OP_MUL &&
                        cgraph->nodes[fb0.next_i + 6]->op == GGML_OP_ADD) {
                        const int k0 = fb0.next_i;
                        const ggml_tensor * mul_w   = cgraph->nodes[k0 + 0];
                        const ggml_tensor * moe_out = cgraph->nodes[k0 + 1];
                        const ggml_tensor * a1      = cgraph->nodes[k0 + 2];
                        const ggml_tensor * m1      = cgraph->nodes[k0 + 3];
                        const ggml_tensor * a2      = cgraph->nodes[k0 + 4];
                        const ggml_tensor * m2      = cgraph->nodes[k0 + 5];
                        ggml_tensor       * out     = cgraph->nodes[k0 + 6];
                        const ggml_tensor * weights = (mul_w->src[0] == fb0.out) ? mul_w->src[1]
                                                    : (mul_w->src[1] == fb0.out ? mul_w->src[0] : nullptr);
                        const bool out_ok =
                            weights != nullptr && weights->type == GGML_TYPE_F32 &&
                            moe_out->src[0] == mul_w &&
                            moe_out->ne[0] == out->ne[0] && moe_out->ne[1] == 1 && moe_out->ne[2] == 1 &&
                            out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                            out->ne[1] == 1 && out->ne[2] == 1 && out->ne[3] == 1 &&
                            ((out->src[0] == m1 && out->src[1] == m2) || (out->src[1] == m1 && out->src[0] == m2));
                        if (out_ok) {
                            auto is_vec_param = [&](const ggml_tensor * t) {
                                return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                                       (t->ne[0] == out->ne[0] || t->ne[0] == 1) &&
                                       t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
                            };
                            auto is_main_act = [&](const ggml_tensor * t) {
                                return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_are_same_shape(t, out);
                            };
                            const ggml_tensor * hb = (a1->src[0] == moe_out) ? a1->src[1]
                                                   : (a1->src[1] == moe_out ? a1->src[0] : nullptr);
                            const ggml_tensor * hs = (m1->src[0] == a1) ? m1->src[1]
                                                   : (m1->src[1] == a1 ? m1->src[0] : nullptr);
                            const ggml_tensor * r  = is_main_act(a2->src[0]) ? a2->src[0]
                                                   : (is_main_act(a2->src[1]) ? a2->src[1] : nullptr);
                            const ggml_tensor * rb = r ? ((r == a2->src[0]) ? a2->src[1] : a2->src[0]) : nullptr;
                            const ggml_tensor * rs = (m2->src[0] == a2) ? m2->src[1]
                                                   : (m2->src[1] == a2 ? m2->src[0] : nullptr);
                            if (hb && r && is_vec_param(hb) && is_vec_param(hs) && is_vec_param(rb) && is_vec_param(rs) &&
                                out->data != fb0.base->src[3]->data && out->data != weights->data) {
                                int idxs[28];
                                ggml_op ops[28];
                                int n_all = 0;
                                for (int q = 0; q < fb0.n_idxs; ++q) { idxs[n_all] = fb0.idxs[q]; ops[n_all] = fb0.ops[q]; ++n_all; }
                                for (int q = 0; q < 7; ++q)          { idxs[n_all] = k0 + q;      ops[n_all] = cgraph->nodes[k0 + q]->op; ++n_all; }
                                const int out_idx = k0 + 6;
                                if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_all, ops, &out_idx, 1)) {
                                    const ggml_tensor * dfl = fb0.base;
                                    const int32_t * op_p = reinterpret_cast<const int32_t *>(dfl->op_params);
                                    const uint32_t group_size = static_cast<uint32_t>(op_p[1]);
                                    const uint32_t rank       = static_cast<uint32_t>(op_p[2]);
                                    const bool has_svdq = (rank > 0u && dfl->src[5] && dfl->src[6]);
                                    const bool has_se   = (fb0.se_ids != nullptr && fb0.se_w != nullptr);
                                    if (!has_svdq || ensure_z_bo(4096u)) {
                                        uint64_t vax=0, vaids=0, vasei=0, vaw=0, vap=0, vas=0, valut=0, val1=0, val2=0, vase=0;
                                        uint64_t vahb=0, vahs=0, var=0, varb=0, vars=0, vad=0;
                                        uint64_t varp=0, vaci=0, vacv=0, vab=0;
                                        kiln_gpu_buffer *box=nullptr,*boids=nullptr,*bosei=nullptr,*bow=nullptr,*bop=nullptr,*bos=nullptr,*bolut=nullptr,*bol1=nullptr,*bol2=nullptr,*bose=nullptr;
                                        kiln_gpu_buffer *bohb=nullptr,*bohs=nullptr,*bor=nullptr,*borb=nullptr,*bors=nullptr,*bod=nullptr;
                                        kiln_gpu_buffer *borp=nullptr,*boci=nullptr,*bocv=nullptr,*bob=nullptr;
                                        bool ok_va =
                                            resolve_tensor_va(dfl->src[3], vax, box) && resolve_tensor_va(dfl->src[4], vaids, boids) &&
                                            resolve_tensor_va(weights, vaw, bow) &&
                                            resolve_tensor_va(dfl->src[0], vap, bop) && resolve_tensor_va(dfl->src[1], vas, bos) &&
                                            resolve_tensor_va(dfl->src[2], valut, bolut) &&
                                            resolve_tensor_va(hb, vahb, bohb) && resolve_tensor_va(hs, vahs, bohs) &&
                                            resolve_tensor_va(r, var, bor) && resolve_tensor_va(rb, varb, borb) &&
                                            resolve_tensor_va(rs, vars, bors) && resolve_tensor_va(out, vad, bod) &&
                                            (!has_svdq || (resolve_tensor_va(dfl->src[5], val1, bol1) && resolve_tensor_va(dfl->src[6], val2, bol2))) &&
                                            (!has_se   || (resolve_tensor_va(fb0.se_ids, vasei, bosei) && resolve_tensor_va(fb0.se_w, vase, bose))) &&
                                            (!fb0.csr  || (resolve_tensor_va(fb0.csr->src[0], varp, borp) &&
                                                           resolve_tensor_va(fb0.csr->src[1], vaci, boci) &&
                                                           resolve_tensor_va(fb0.csr->src[2], vacv, bocv))) &&
                                            (!fb0.bias || resolve_tensor_va(fb0.bias, vab, bob));
                                        if (ok_va) {
                                            kiln_va_range dsts[1], srcs[5];
                                            int nd = 0, ns = 0;
                                            if (resolve_tensor_va_range(out, dsts[nd])) ++nd;
                                            if (resolve_tensor_va_range(dfl->src[3], srcs[ns])) ++ns;
                                            if (resolve_tensor_va_range(dfl->src[4], srcs[ns])) ++ns;
                                            if (resolve_tensor_va_range(weights, srcs[ns])) ++ns;
                                            if (resolve_tensor_va_range(r, srcs[ns])) ++ns;
                                            bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                                            state->cur_barrier = need_b ? 1 : 0;
                                            state->cur_issued_barrier = false;
                                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                                            std::chrono::steady_clock::time_point t0;
                                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                                            const uint32_t d_in     = static_cast<uint32_t>(dfl->src[3]->ne[0]);
                                            const uint32_t d_out    = static_cast<uint32_t>(out->ne[0]);
                                            const uint32_t n_expert = static_cast<uint32_t>(dfl->src[0]->ne[2]);
                                            const uint32_t n_se     = has_se ? static_cast<uint32_t>(fb0.se_ids->ne[0]) : 0u;
                                            uint64_t vaz = 0;
                                            kiln_gpu_buffer * boz = nullptr;
                                            if (has_svdq) {
                                                boz = state->svdq_z_bo;
                                                vaz = kiln_gpu_buffer_address(boz);
                                                ggml_kiln::ka_zaya_svdq_l2_se_t l2k = {};
                                                l2k.x_va      = vax;
                                                l2k.l2a_va    = val2;
                                                l2k.l2b_va    = 0;
                                                l2k.ids_va    = vaids;
                                                l2k.se_ids_va = vasei;
                                                l2k.w_va      = vaw;
                                                l2k.za_va     = vaz;
                                                l2k.zb_va     = 0;
                                                l2k.d_in      = d_in;
                                                l2k.rank      = rank;
                                                l2k.n_expert  = n_expert;
                                                l2k.n_se      = n_se;
                                                l2k.l2_nb1    = static_cast<uint32_t>(dfl->src[6]->nb[1]);
                                                l2k.l2_nb2    = static_cast<uint32_t>(dfl->src[6]->nb[2]);
                                                kiln_gpu_buffer * l2b[6] = { box, bol2, boids, bow, boz, bosei };
                                                int rc_l2 = launch_async_locked(state, state->kernels.zaya_svdquant_l2_se_f32,
                                                                                128u, rank, 1u, &l2k, l2b, has_se ? 6u : 5u, 4);
                                                if (rc_l2 != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                            }
                                            uint32_t wpg_shift = 0u;
                                            while ((1u << wpg_shift) < (group_size / 8u)) ++wpg_shift;
                                            ggml_kiln::ka_zaya_flute_se_dr_t ka = {};
                                            ka.x_va       = vax;
                                            ka.ids_va     = vaids;
                                            ka.se_ids_va  = vasei;
                                            ka.weights_va = vaw;
                                            ka.p_va       = vap;
                                            ka.s_va       = vas;
                                            ka.lut_va     = valut;
                                            ka.l1_va      = val1;
                                            ka.z_va       = vaz;
                                            ka.se_va      = vase;
                                            ka.hb_va      = vahb;
                                            ka.hs_va      = vahs;
                                            ka.r_va       = var;
                                            ka.rb_va      = varb;
                                            ka.rs_va      = vars;
                                            ka.dst_va     = vad;
                                            ka.d_out      = d_out;
                                            ka.n_words    = d_in / 8u;
                                            ka.wpg_shift  = wpg_shift;
                                            ka.rank       = has_svdq ? rank : 0u;
                                            ka.n_expert   = n_expert;
                                            ka.n_se       = n_se;
                                            ka.p_nb1      = static_cast<uint32_t>(dfl->src[0]->nb[1]);
                                            ka.p_nb2      = static_cast<uint32_t>(dfl->src[0]->nb[2]);
                                            ka.s_nb1      = static_cast<uint32_t>(dfl->src[1]->nb[1]);
                                            ka.s_nb2      = static_cast<uint32_t>(dfl->src[1]->nb[2]);
                                            ka.l1_nb1     = has_svdq ? static_cast<uint32_t>(dfl->src[5]->nb[1]) : 0u;
                                            ka.l1_nb2     = has_svdq ? static_cast<uint32_t>(dfl->src[5]->nb[2]) : 0u;
                                            ka.se_nb1     = has_se ? static_cast<uint32_t>(fb0.se_w->nb[1]) : 0u;
                                            ka.se_nb2     = has_se ? static_cast<uint32_t>(fb0.se_w->nb[2]) : 0u;
                                            ka.res_flags  = (hb->ne[0] > 1 ? 1u : 0u) | (hs->ne[0] > 1 ? 2u : 0u) |
                                                            (rb->ne[0] > 1 ? 4u : 0u) | (rs->ne[0] > 1 ? 8u : 0u) |
                                                            (fb0.csr ? 16u : 0u) |
                                                            ((fb0.csr && fb0.csr->src[2]->type == GGML_TYPE_F16) ? 32u : 0u) |
                                                            (fb0.bias ? 64u : 0u);
                                            ka.rp_va      = varp;
                                            ka.ci_va      = vaci;
                                            ka.cv_va      = vacv;
                                            ka.bias_va    = vab;
                                            kiln_gpu_buffer * bufs[20] = { box, boids, bow, bop, bos, bolut, bohb, bohs, bor, borb, bors, bod };
                                            uint32_t nb = 12u;
                                            if (has_svdq) { bufs[nb++] = bol1; bufs[nb++] = boz; }
                                            if (has_se)   { bufs[nb++] = bosei; bufs[nb++] = bose; }
                                            if (fb0.csr)  { bufs[nb++] = borp; bufs[nb++] = boci; bufs[nb++] = bocv; }
                                            if (fb0.bias) { bufs[nb++] = bob; }
                                            int rc = launch_async_locked(state, state->kernels.zaya_flute_se_dr_bs1,
                                                                         64u, div_ceil_u32(d_out, 8u), 1u,
                                                                         &ka, bufs, nb, has_svdq ? 2 : 4);
                                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                            if (profile_ops) {
                                                (void) kiln_gpu_flush(state->gpu);
                                                ensure_idle_locked(state);
                                                state->prof_op_ns[GGML_OP_FLUTE_LUT_MUL_MAT_ID] += static_cast<uint64_t>(
                                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                                            }
                                            if (collect_stats || profile_ops) {
                                                state->prof_op_nodes[GGML_OP_FLUTE_LUT_MUL_MAT_ID]++;
                                                state->prof_op_launches[GGML_OP_FLUTE_LUT_MUL_MAT_ID] += (state->prof_launches - lb);
                                                state->prof_op_barriers[GGML_OP_FLUTE_LUT_MUL_MAT_ID] += (state->prof_barriers - bb);
                                            }
                                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                                            for (int di = 0; di < nd; ++di) record_dirty_range_locked(state, dsts[di]);
                                            for (int si = 0; si < ns; ++si) state->read_ranges.push_back(srcs[si]);
                                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                                            i = k0 + 6;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Pattern 0E-moe: Single FLUTE4B[+SVDQ][+CSR][+bias][+SE Q8_0] (bs=1, n_used 1..32, e.g. Qwen4 down)
                    {
                        const int out_idx = fb0.next_i - 1;
                        if (ggml_can_fuse_subgraph_ext(cgraph, fb0.idxs, fb0.n_idxs, fb0.ops, &out_idx, 1)) {
                            const ggml_tensor * dfl = fb0.base;
                            ggml_tensor       * out = fb0.out;
                            const int32_t * op_p = reinterpret_cast<const int32_t *>(dfl->op_params);
                            const uint32_t group_size = static_cast<uint32_t>(op_p[1]);
                            const uint32_t rank       = static_cast<uint32_t>(op_p[2]);
                            const uint32_t n_used     = static_cast<uint32_t>(dfl->ne[1]);
                            const bool has_svdq = (rank > 0u && dfl->src[5] && dfl->src[6]);
                            const bool has_se   = (fb0.se_ids != nullptr && fb0.se_w != nullptr);
                            const bool x_ok     = (dfl->src[3]->ne[1] == 1 || dfl->src[3]->ne[1] == dfl->ne[1]) &&
                                                  fits_u32_size(dfl->src[3]->nb[1]);
                            if (x_ok && out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                                out->ne[0] == dfl->ne[0] && out->ne[1] == dfl->ne[1] && out->ne[2] == 1 && out->ne[3] == 1 &&
                                out->data != dfl->src[3]->data && out->data != dfl->src[4]->data &&
                                (!has_svdq || ensure_z_bo(std::max<size_t>(4096u, static_cast<size_t>(n_used) * 256u)))) {
                                uint64_t vax=0, vaids=0, vasei=0, vap=0, vas=0, valut=0, val1=0, val2=0, vase=0, vad=0;
                                uint64_t varp=0, vaci=0, vacv=0, vab=0;
                                kiln_gpu_buffer *box=nullptr,*boids=nullptr,*bosei=nullptr,*bop=nullptr,*bos=nullptr,*bolut=nullptr,*bol1=nullptr,*bol2=nullptr,*bose=nullptr,*bod=nullptr;
                                kiln_gpu_buffer *borp=nullptr,*boci=nullptr,*bocv=nullptr,*bob=nullptr;
                                bool ok_va =
                                    resolve_tensor_va(dfl->src[3], vax, box) && resolve_tensor_va(dfl->src[4], vaids, boids) &&
                                    resolve_tensor_va(dfl->src[0], vap, bop) && resolve_tensor_va(dfl->src[1], vas, bos) &&
                                    resolve_tensor_va(dfl->src[2], valut, bolut) && resolve_tensor_va(out, vad, bod) &&
                                    (!has_svdq || (resolve_tensor_va(dfl->src[5], val1, bol1) && resolve_tensor_va(dfl->src[6], val2, bol2))) &&
                                    (!has_se   || (resolve_tensor_va(fb0.se_ids, vasei, bosei) && resolve_tensor_va(fb0.se_w, vase, bose))) &&
                                    (!fb0.csr  || (resolve_tensor_va(fb0.csr->src[0], varp, borp) &&
                                                   resolve_tensor_va(fb0.csr->src[1], vaci, boci) &&
                                                   resolve_tensor_va(fb0.csr->src[2], vacv, bocv))) &&
                                    (!fb0.bias || resolve_tensor_va(fb0.bias, vab, bob));
                                if (ok_va) {
                                    kiln_va_range dsts[1], srcs[3];
                                    int nd = 0, ns = 0;
                                    if (resolve_tensor_va_range(out, dsts[nd])) ++nd;
                                    if (resolve_tensor_va_range(dfl->src[3], srcs[ns])) ++ns;
                                    if (resolve_tensor_va_range(dfl->src[4], srcs[ns])) ++ns;
                                    bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                                    state->cur_barrier = need_b ? 1 : 0;
                                    state->cur_issued_barrier = false;
                                    const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                                    std::chrono::steady_clock::time_point t0;
                                    if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                                    const uint32_t d_in     = static_cast<uint32_t>(dfl->src[3]->ne[0]);
                                    const uint32_t d_out    = static_cast<uint32_t>(out->ne[0]);
                                    const uint32_t n_expert = static_cast<uint32_t>(dfl->src[0]->ne[2]);
                                    const uint32_t n_se     = has_se ? static_cast<uint32_t>(fb0.se_ids->ne[0]) : 0u;
                                    const uint32_t x_nb1    = (dfl->src[3]->ne[1] > 1) ? static_cast<uint32_t>(dfl->src[3]->nb[1]) : 0u;
                                    uint64_t vaz = 0;
                                    kiln_gpu_buffer * boz = nullptr;
                                    if (has_svdq) {
                                        boz = state->svdq_z_bo;
                                        vaz = kiln_gpu_buffer_address(boz);
                                        ggml_kiln::ka_zaya_svdq_l2_se_t l2k = {};
                                        l2k.x_va      = vax;
                                        l2k.l2a_va    = val2;
                                        l2k.l2b_va    = 0;
                                        l2k.ids_va    = vaids;
                                        l2k.se_ids_va = vasei;
                                        l2k.w_va      = 0;
                                        l2k.za_va     = vaz;
                                        l2k.zb_va     = 0;
                                        l2k.d_in      = d_in;
                                        l2k.rank      = rank;
                                        l2k.n_expert  = n_expert;
                                        l2k.n_se      = n_se;
                                        l2k.l2_nb1    = static_cast<uint32_t>(dfl->src[6]->nb[1]);
                                        l2k.l2_nb2    = static_cast<uint32_t>(dfl->src[6]->nb[2]);
                                        l2k.x_nb1     = x_nb1;
                                        kiln_gpu_buffer * l2b[5] = { box, bol2, boids, boz, bosei };
                                        int rc_l2 = launch_async_locked(state, state->kernels.zaya_svdquant_l2_se_f32,
                                                                        128u, rank, 1u, &l2k, l2b, has_se ? 5u : 4u, 4, n_used);
                                        if (rc_l2 != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                    }
                                    uint32_t wpg_shift = 0u;
                                    while ((1u << wpg_shift) < (group_size / 8u)) ++wpg_shift;
                                    ggml_kiln::ka_zaya_flute_se_dr_t ka = {};
                                    ka.x_va       = vax;
                                    ka.ids_va     = vaids;
                                    ka.se_ids_va  = vasei;
                                    ka.weights_va = 0;
                                    ka.p_va       = vap;
                                    ka.s_va       = vas;
                                    ka.lut_va     = valut;
                                    ka.l1_va      = val1;
                                    ka.z_va       = vaz;
                                    ka.se_va      = vase;
                                    ka.dst_va     = vad;
                                    ka.d_out      = d_out;
                                    ka.n_words    = d_in / 8u;
                                    ka.wpg_shift  = wpg_shift;
                                    ka.rank       = has_svdq ? rank : 0u;
                                    ka.n_expert   = n_expert;
                                    ka.n_se       = n_se;
                                    ka.p_nb1      = static_cast<uint32_t>(dfl->src[0]->nb[1]);
                                    ka.p_nb2      = static_cast<uint32_t>(dfl->src[0]->nb[2]);
                                    ka.s_nb1      = static_cast<uint32_t>(dfl->src[1]->nb[1]);
                                    ka.s_nb2      = static_cast<uint32_t>(dfl->src[1]->nb[2]);
                                    ka.l1_nb1     = has_svdq ? static_cast<uint32_t>(dfl->src[5]->nb[1]) : 0u;
                                    ka.l1_nb2     = has_svdq ? static_cast<uint32_t>(dfl->src[5]->nb[2]) : 0u;
                                    ka.se_nb1     = has_se ? static_cast<uint32_t>(fb0.se_w->nb[1]) : 0u;
                                    ka.se_nb2     = has_se ? static_cast<uint32_t>(fb0.se_w->nb[2]) : 0u;
                                    ka.res_flags  = 128u |
                                                    (fb0.csr ? 16u : 0u) |
                                                    ((fb0.csr && fb0.csr->src[2]->type == GGML_TYPE_F16) ? 32u : 0u) |
                                                    (fb0.bias ? 64u : 0u);
                                    ka.x_nb1      = x_nb1;
                                    ka.rp_va      = varp;
                                    ka.ci_va      = vaci;
                                    ka.cv_va      = vacv;
                                    ka.bias_va    = vab;
                                    kiln_gpu_buffer * bufs[16] = { box, boids, bop, bos, bolut, bod };
                                    uint32_t nb = 6u;
                                    if (has_svdq) { bufs[nb++] = bol1; bufs[nb++] = boz; }
                                    if (has_se)   { bufs[nb++] = bosei; bufs[nb++] = bose; }
                                    if (fb0.csr)  { bufs[nb++] = borp; bufs[nb++] = boci; bufs[nb++] = bocv; }
                                    if (fb0.bias) { bufs[nb++] = bob; }
                                    int rc = launch_async_locked(state, state->kernels.zaya_flute_se_dr_bs1,
                                                                 64u, div_ceil_u32(d_out, 8u), n_used,
                                                                 &ka, bufs, nb, has_svdq ? 2 : 4);
                                    if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                    if (profile_ops) {
                                        (void) kiln_gpu_flush(state->gpu);
                                        ensure_idle_locked(state);
                                        state->prof_op_ns[GGML_OP_FLUTE_LUT_MUL_MAT_ID] += static_cast<uint64_t>(
                                            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                                    }
                                    if (collect_stats || profile_ops) {
                                        state->prof_op_nodes[GGML_OP_FLUTE_LUT_MUL_MAT_ID]++;
                                        state->prof_op_launches[GGML_OP_FLUTE_LUT_MUL_MAT_ID] += (state->prof_launches - lb);
                                        state->prof_op_barriers[GGML_OP_FLUTE_LUT_MUL_MAT_ID] += (state->prof_barriers - bb);
                                    }
                                    if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                                    for (int di = 0; di < nd; ++di) record_dirty_range_locked(state, dsts[di]);
                                    for (int si = 0; si < ns; ++si) state->read_ranges.push_back(srcs[si]);
                                    if (sync_op && state->pending_async) ensure_idle_locked(state);
                                    i = out_idx;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // Pattern 0F: Fused 4-output Q8_0/Q6_K matvec sharing x (Q + K + V_cur + V_del, bs=1 -> 1 launch!)
            if (node->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT &&
                cgraph->nodes[i + 3]->op == GGML_OP_MUL_MAT) {
                ggml_tensor * m0 = cgraph->nodes[i + 0];
                ggml_tensor * m1 = cgraph->nodes[i + 1];
                ggml_tensor * m2 = cgraph->nodes[i + 2];
                ggml_tensor * m3 = cgraph->nodes[i + 3];
                const ggml_tensor * x  = m0->src[1];
                const ggml_tensor * w0 = m0->src[0];
                const ggml_tensor * w1 = m1->src[0];
                const ggml_tensor * w2 = m2->src[0];
                const ggml_tensor * w3 = m3->src[0];
                const bool qkv4_q8 = (w0 && w0->type == GGML_TYPE_Q8_0 && x && (x->ne[0] % 32) == 0);
                const bool qkv4_q6 = (w0 && w0->type == GGML_TYPE_Q6_K && x && (x->ne[0] % 256) == 0);
                if (x && w0 && w1 && w2 && w3 && (qkv4_q8 || qkv4_q6) &&
                    m1->src[1] == x && m2->src[1] == x && m3->src[1] == x &&
                    x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
                    x->ne[1] == 1 && x->ne[2] == 1 && x->ne[3] == 1 &&
                    w1->type == w0->type && w2->type == w0->type && w3->type == w0->type &&
                    w0->ne[0] == x->ne[0] && w1->ne[0] == x->ne[0] && w2->ne[0] == x->ne[0] && w3->ne[0] == x->ne[0] &&
                    w0->ne[2] == 1 && w0->ne[3] == 1 && w1->ne[2] == 1 && w1->ne[3] == 1 &&
                    w2->ne[2] == 1 && w2->ne[3] == 1 && w3->ne[2] == 1 && w3->ne[3] == 1 &&
                    w0->nb[1] == w1->nb[1] && w0->nb[1] == w2->nb[1] && w0->nb[1] == w3->nb[1] &&
                    fits_u32_size(w0->nb[1]) &&
                    m0->type == GGML_TYPE_F32 && m1->type == GGML_TYPE_F32 &&
                    m2->type == GGML_TYPE_F32 && m3->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(m0) && ggml_is_contiguous(m1) &&
                    ggml_is_contiguous(m2) && ggml_is_contiguous(m3) &&
                    m0->ne[1] == 1 && m1->ne[1] == 1 && m2->ne[1] == 1 && m3->ne[1] == 1 &&
                    m0->data != x->data && m1->data != x->data && m2->data != x->data && m3->data != x->data) {
                    uint64_t vaw0=0, vaw1=0, vaw2=0, vaw3=0, vax=0, vad0=0, vad1=0, vad2=0, vad3=0;
                    kiln_gpu_buffer *bow0=nullptr,*bow1=nullptr,*bow2=nullptr,*bow3=nullptr,*box=nullptr,*bod0=nullptr,*bod1=nullptr,*bod2=nullptr,*bod3=nullptr;
                    if (resolve_tensor_va(w0, vaw0, bow0) && resolve_tensor_va(w1, vaw1, bow1) &&
                        resolve_tensor_va(w2, vaw2, bow2) && resolve_tensor_va(w3, vaw3, bow3) &&
                        resolve_tensor_va(x,  vax,  box)  && resolve_tensor_va(m0, vad0, bod0) &&
                        resolve_tensor_va(m1, vad1, bod1) && resolve_tensor_va(m2, vad2, bod2) &&
                        resolve_tensor_va(m3, vad3, bod3)) {
                        kiln_va_range dsts[4], srcs[5];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(m0, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(m1, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(m2, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(m3, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(x,  srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(w0, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(w1, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(w2, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(w3, srcs[ns])) ++ns;
                        bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_b ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_mul_mat_qkv4_t ka = {};
                        ka.wq_va    = vaw0;
                        ka.wk_va    = vaw1;
                        ka.wvc_va   = vaw2;
                        ka.wvd_va   = vaw3;
                        ka.x_va     = vax;
                        ka.dstq_va  = vad0;
                        ka.dstk_va  = vad1;
                        ka.dstvc_va = vad2;
                        ka.dstvd_va = vad3;
                        ka.K_blk    = static_cast<uint32_t>(x->ne[0] / (qkv4_q6 ? 256 : 32));
                        ka.nq       = static_cast<uint32_t>(m0->ne[0]);
                        ka.nk       = static_cast<uint32_t>(m1->ne[0]);
                        ka.nvc      = static_cast<uint32_t>(m2->ne[0]);
                        ka.nvd      = static_cast<uint32_t>(m3->ne[0]);
                        ka.nb01     = static_cast<uint32_t>(w0->nb[1]);
                        const uint32_t g_tot = div_ceil_u32(ka.nq, 4u) + div_ceil_u32(ka.nk, 4u) +
                                               div_ceil_u32(ka.nvc, 4u) + div_ceil_u32(ka.nvd, 4u);
                        kiln_gpu_buffer * bufs[9] = { bow0, bow1, bow2, bow3, box, bod0, bod1, bod2, bod3 };
                        const int qkv4_kidx = qkv4_q6 ? state->kernels.mul_mat_qkv4_q6_K : state->kernels.mul_mat_qkv4_q8_0;
                        int rc = launch_async_locked(state, qkv4_kidx,
                                                     128u, g_tot, 1u, &ka, bufs, 9u, 4);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_MUL_MAT] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_MUL_MAT]++;
                            state->prof_op_launches[GGML_OP_MUL_MAT] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_MUL_MAT] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int di = 0; di < nd; ++di) record_dirty_range_locked(state, dsts[di]);
                        for (int si = 0; si < ns; ++si) state->read_ranges.push_back(srcs[si]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 3;
                        continue;
                    }
                }
            }

            // Pattern 0F2: Fused 3-output Q6_K matvec sharing x (bs=1) -> mul_mat_qkv3_q6_K_r2
            // Fuses wqkv+z+beta (30 GDN layers) and wq+wk+wv (10 Full Attn layers): -80 launches/tok.
            if (node->op == GGML_OP_MUL_MAT && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT) {
                ggml_tensor * m0 = cgraph->nodes[i + 0];
                ggml_tensor * m1 = cgraph->nodes[i + 1];
                ggml_tensor * m2 = cgraph->nodes[i + 2];
                const ggml_tensor * x  = m0->src[1];
                const ggml_tensor * w0 = m0->src[0];
                const ggml_tensor * w1 = m1->src[0];
                const ggml_tensor * w2 = m2->src[0];
                if (x && w0 && w1 && w2 &&
                    ((w0->type == GGML_TYPE_Q6_K) || ((w0->type == GGML_TYPE_Q4_K || w0->type == GGML_TYPE_PQ4_1) && x->ne[1] == 1)) && w1->type == w0->type && w2->type == w0->type &&
                    (x->ne[0] % 256) == 0 && (x->ne[0] / 256) <= 64 &&
                    m1->src[1] == x && m2->src[1] == x &&
                    x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
                    x->ne[1] >= 1 && x->ne[1] <= 5 && x->ne[2] == 1 && x->ne[3] == 1 &&
                    w0->ne[0] == x->ne[0] && w1->ne[0] == x->ne[0] && w2->ne[0] == x->ne[0] &&
                    w0->ne[2] == 1 && w0->ne[3] == 1 && w1->ne[2] == 1 && w1->ne[3] == 1 &&
                    w2->ne[2] == 1 && w2->ne[3] == 1 &&
                    w0->nb[1] == w1->nb[1] && w0->nb[1] == w2->nb[1] && fits_u32_size(w0->nb[1]) &&
                    m0->type == GGML_TYPE_F32 && m1->type == GGML_TYPE_F32 && m2->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(m0) && ggml_is_contiguous(m1) && ggml_is_contiguous(m2) &&
                    m0->ne[1] == x->ne[1] && m1->ne[1] == x->ne[1] && m2->ne[1] == x->ne[1] &&
                    m0->data != x->data && m1->data != x->data && m2->data != x->data &&
                    m0->data != m1->data && m0->data != m2->data && m1->data != m2->data) {
                    uint64_t vaw0=0, vaw1=0, vaw2=0, vax=0, vad0=0, vad1=0, vad2=0;
                    kiln_gpu_buffer *bow0=nullptr,*bow1=nullptr,*bow2=nullptr,*box=nullptr,*bod0=nullptr,*bod1=nullptr,*bod2=nullptr;
                    if (resolve_tensor_va(w0, vaw0, bow0) && resolve_tensor_va(w1, vaw1, bow1) &&
                        resolve_tensor_va(w2, vaw2, bow2) && resolve_tensor_va(x, vax, box) &&
                        resolve_tensor_va(m0, vad0, bod0) && resolve_tensor_va(m1, vad1, bod1) &&
                        resolve_tensor_va(m2, vad2, bod2)) {
                        kiln_va_range dsts[3], srcs[4];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(m0, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(m1, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(m2, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(x,  srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(w0, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(w1, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(w2, srcs[ns])) ++ns;
                        bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_b ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_mul_mat_qkv3_t ka = {};
                        ka.w0_va = vaw0;
                        ka.w1_va = vaw1;
                        ka.w2_va = vaw2;
                        ka.x_va  = vax;
                        ka.d0_va = vad0;
                        ka.d1_va = vad1;
                        ka.d2_va = vad2;
                        ka.K_blk = static_cast<uint32_t>(x->ne[0] / (w0->type == GGML_TYPE_PQ4_1 ? 128 : 256));
                        ka.n0    = static_cast<uint32_t>(m0->ne[0]);
                        ka.n1    = static_cast<uint32_t>(m1->ne[0]);
                        ka.n2    = static_cast<uint32_t>(m2->ne[0]);
                        ka.nb01  = static_cast<uint32_t>(w0->nb[1]);
                        ka.pad   = static_cast<uint32_t>(x->ne[1]);
                        static const char * q6_r4_env = std::getenv("GGML_KILN_Q6_R4");
                        const bool use_qkv_r4 = (w0->type == GGML_TYPE_Q6_K) && (x->ne[1] == 3 || x->ne[1] == 4) && (!q6_r4_env || std::strcmp(q6_r4_env, "0") != 0);
                        const uint32_t rpw = use_qkv_r4 ? 16u : 8u;
                        const uint32_t g_tot = div_ceil_u32(ka.n0, rpw) + div_ceil_u32(ka.n1, rpw) + div_ceil_u32(ka.n2, rpw);
                        kiln_gpu_buffer * bufs[7] = { bow0, bow1, bow2, box, bod0, bod1, bod2 };
                        int qkv3_q4_kidx = state->kernels.mul_mat_qkv3_q4_K_r2;
                        if (w0->type == GGML_TYPE_PQ4_1 && x->ne[1] == 1) {
                            uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                            if (!ensure_q8_pq_locked(state, vax, box, static_cast<uint32_t>(x->ne[0]), 1u,
                                                     static_cast<uint32_t>(x->nb[1]), q8_va, q8_bo, q8_st)) {
                                ensure_idle_locked(state); return GGML_STATUS_FAILED;
                            }
                            ka.x_va = q8_va;
                            bufs[3] = q8_bo;
                            qkv3_q4_kidx = state->kernels.mul_mat_qkv3_pq4_1_q8_r2;
                        } else if (w0->type == GGML_TYPE_Q4_K && use_q4_dot4_enabled() && x->ne[1] == 1) {
                            uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                            if (ensure_q8_1_locked(state, vax, box, static_cast<uint32_t>(x->ne[0]), 1u,
                                                   static_cast<uint32_t>(x->nb[1]), q8_va, q8_bo, q8_st)) {
                                ka.x_va = q8_va;
                                bufs[3] = q8_bo;
                                qkv3_q4_kidx = state->kernels.mul_mat_qkv3_q4_K_q8_r2;
                            }
                        }
                        const int qkv3_kidx = (w0->type == GGML_TYPE_Q4_K || w0->type == GGML_TYPE_PQ4_1)
                            ? qkv3_q4_kidx
                            : ((x->ne[1] == 1)
                            ? state->kernels.mul_mat_qkv3_q6_K_r2
                            : (use_qkv_r4
                                ? ((x->ne[1] == 3)
                                    ? state->kernels.mul_mat_qkv3_q6_K_r4_m3
                                    : state->kernels.mul_mat_qkv3_q6_K_r4_m4)
                                : ((x->ne[1] == 3)
                                    ? state->kernels.mul_mat_qkv3_q6_K_r2_m3
                                    : state->kernels.mul_mat_qkv3_q6_K_r2_m5)));
                        int rc = launch_async_locked(state, qkv3_kidx,
                                                     128u, g_tot, 1u, &ka, bufs, 7u, 4);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_MUL_MAT] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_MUL_MAT]++;
                            state->prof_op_launches[GGML_OP_MUL_MAT] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_MUL_MAT] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int di = 0; di < nd; ++di) record_dirty_range_locked(state, dsts[di]);
                        for (int si = 0; si < ns; ++si) state->read_ranges.push_back(srcs[si]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 2;
                        continue;
                    }
                }
            }

            // Pattern 0G: Fused bs=1 F32 MUL_MAT + ADD(bias) [+ MUL(prev, eda) + ADD] (ZAYA gate_down + EDA!)
            if (node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_ADD &&
                node->src[0] && node->src[1] &&
                node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
                node->ne[1] == 1 && node->ne[2] == 1 && node->ne[3] == 1 &&
                (node->src[0]->ne[0] % 4) == 0 && node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
                ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1])) {
                const bool try4 = (i + 3 < cgraph->n_nodes &&
                                   cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
                                   cgraph->nodes[i + 3]->op == GGML_OP_ADD &&
                                   ggml_can_fuse_subgraph(cgraph, i,
                                       { GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD },
                                       { i + 3 }));
                const bool try2 = (!try4 && ggml_can_fuse_subgraph(cgraph, i,
                                       { GGML_OP_MUL_MAT, GGML_OP_ADD }, { i + 1 }));
                if (try4 || try2) {
                    const ggml_tensor * mm   = node;
                    const ggml_tensor * add0 = cgraph->nodes[i + 1];
                    const ggml_tensor * w    = mm->src[0];
                    const ggml_tensor * x    = mm->src[1];
                    const ggml_tensor * b    = (add0->src[0] == mm) ? add0->src[1]
                                             : (add0->src[1] == mm ? add0->src[0] : nullptr);
                    ggml_tensor * out = try4 ? cgraph->nodes[i + 3] : cgraph->nodes[i + 1];
                    const ggml_tensor * prev = nullptr;
                    const ggml_tensor * eda  = nullptr;
                    bool eda_ok = true;
                    if (try4) {
                        const ggml_tensor * mul_e = cgraph->nodes[i + 2];
                        const ggml_tensor * add1  = cgraph->nodes[i + 3];
                        eda_ok = ((add1->src[0] == add0 && add1->src[1] == mul_e) ||
                                  (add1->src[1] == add0 && add1->src[0] == mul_e)) &&
                                 mul_e->src[0] && mul_e->src[1] &&
                                 mul_e->src[0]->type == GGML_TYPE_F32 && mul_e->src[1]->type == GGML_TYPE_F32 &&
                                 ggml_is_contiguous(mul_e->src[0]) && ggml_is_contiguous(mul_e->src[1]);
                        if (eda_ok) {
                            if (ggml_are_same_shape(mul_e->src[0], out) &&
                                (mul_e->src[1]->ne[0] == out->ne[0] || mul_e->src[1]->ne[0] == 1) &&
                                mul_e->src[1]->ne[1] == 1 && mul_e->src[1]->ne[2] == 1 && mul_e->src[1]->ne[3] == 1) {
                                prev = mul_e->src[0];
                                eda  = mul_e->src[1];
                            } else if (ggml_are_same_shape(mul_e->src[1], out) &&
                                       (mul_e->src[0]->ne[0] == out->ne[0] || mul_e->src[0]->ne[0] == 1) &&
                                       mul_e->src[0]->ne[1] == 1 && mul_e->src[0]->ne[2] == 1 && mul_e->src[0]->ne[3] == 1) {
                                prev = mul_e->src[1];
                                eda  = mul_e->src[0];
                            } else {
                                eda_ok = false;
                            }
                        }
                    }
                    if (eda_ok && b && b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) &&
                        b->ne[0] == out->ne[0] && b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1 &&
                        out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                        out->ne[0] == mm->ne[0] && out->ne[1] == 1 && out->ne[2] == 1 && out->ne[3] == 1 &&
                        out->data != x->data && out->data != w->data && out->data != b->data &&
                        fits_u32_size(w->nb[1])) {
                        uint64_t vaw=0, vax=0, vab=0, vap=0, vae=0, vad=0;
                        kiln_gpu_buffer *bow=nullptr,*box=nullptr,*bob=nullptr,*bop=nullptr,*boe=nullptr,*bod=nullptr;
                        if (resolve_tensor_va(w, vaw, bow) && resolve_tensor_va(x, vax, box) &&
                            resolve_tensor_va(b, vab, bob) && resolve_tensor_va(out, vad, bod) &&
                            (!try4 || (resolve_tensor_va(prev, vap, bop) && resolve_tensor_va(eda, vae, boe)))) {
                            kiln_va_range dsts[1], srcs[5];
                            int nd = 0, ns = 0;
                            if (resolve_tensor_va_range(out, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(w, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(x, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(b, srcs[ns])) ++ns;
                            if (try4 && resolve_tensor_va_range(prev, srcs[ns])) ++ns;
                            if (try4 && resolve_tensor_va_range(eda, srcs[ns])) ++ns;
                            bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                            state->cur_barrier = need_b ? 1 : 0;
                            state->cur_issued_barrier = false;
                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                            std::chrono::steady_clock::time_point t0;
                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                            ggml_kiln::ka_zaya_gate_down_eda_t ka = {};
                            ka.w_va    = vaw;
                            ka.x_va    = vax;
                            ka.b_va    = vab;
                            ka.prev_va = vap;
                            ka.eda_va  = vae;
                            ka.dst_va  = vad;
                            ka.K       = static_cast<uint32_t>(w->ne[0]);
                            ka.N       = static_cast<uint32_t>(out->ne[0]);
                            ka.nb01    = static_cast<uint32_t>(w->nb[1]);
                            ka.has_eda = try4 ? (1u | (eda->ne[0] > 1 ? 2u : 0u)) : 0u;
                            kiln_gpu_buffer * bufs[6] = { bow, box, bob, bod, bop, boe };
                            int rc = launch_async_locked(state, state->kernels.zaya_gate_down_eda_f32,
                                                         128u, ka.N, 1u,
                                                         &ka, bufs, try4 ? 6u : 4u, 4);
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                            if (profile_ops) {
                                (void) kiln_gpu_flush(state->gpu);
                                ensure_idle_locked(state);
                                state->prof_op_ns[GGML_OP_MUL_MAT] += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                            }
                            if (collect_stats || profile_ops) {
                                state->prof_op_nodes[GGML_OP_MUL_MAT]++;
                                state->prof_op_launches[GGML_OP_MUL_MAT] += (state->prof_launches - lb);
                                state->prof_op_barriers[GGML_OP_MUL_MAT] += (state->prof_barriers - bb);
                            }
                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                            for (int di = 0; di < nd; ++di) record_dirty_range_locked(state, dsts[di]);
                            for (int si = 0; si < ns; ++si) state->read_ranges.push_back(srcs[si]);
                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                            i += try4 ? 3 : 1;
                            continue;
                        }
                    }
                }
            }

            // Pattern 0H: Fused ZayaResScale(5 ops) + RMS_NORM + MUL -> 1 kernel (both tg & pp!)
            if (node->op == GGML_OP_ADD && i + 6 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                cgraph->nodes[i + 3]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 4]->op == GGML_OP_ADD &&
                cgraph->nodes[i + 5]->op == GGML_OP_RMS_NORM &&
                cgraph->nodes[i + 6]->op == GGML_OP_MUL &&
                ggml_can_fuse_subgraph(cgraph, i,
                    { GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL },
                    { i + 4, i + 6 })) {
                const ggml_tensor * n0 = node;
                const ggml_tensor * n1 = cgraph->nodes[i + 1];
                const ggml_tensor * n2 = cgraph->nodes[i + 2];
                const ggml_tensor * n3 = cgraph->nodes[i + 3];
                ggml_tensor       * n4 = cgraph->nodes[i + 4];
                const ggml_tensor * n5 = cgraph->nodes[i + 5];
                ggml_tensor       * n6 = cgraph->nodes[i + 6];
                auto is_vp = [&](const ggml_tensor * t) {
                    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                           (t->ne[0] == n4->ne[0] || t->ne[0] == 1) &&
                           t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
                };
                auto is_act = [&](const ggml_tensor * t) {
                    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_are_same_shape(t, n4);
                };
                const ggml_tensor * h  = is_act(n0->src[0]) ? n0->src[0] : (is_act(n0->src[1]) ? n0->src[1] : nullptr);
                const ggml_tensor * hb = h ? ((h == n0->src[0]) ? n0->src[1] : n0->src[0]) : nullptr;
                const ggml_tensor * hs = (n1->src[0] == n0) ? n1->src[1] : (n1->src[1] == n0 ? n1->src[0] : nullptr);
                const ggml_tensor * r  = is_act(n2->src[0]) ? n2->src[0] : (is_act(n2->src[1]) ? n2->src[1] : nullptr);
                const ggml_tensor * rb = r ? ((r == n2->src[0]) ? n2->src[1] : n2->src[0]) : nullptr;
                const ggml_tensor * rs = (n3->src[0] == n2) ? n3->src[1] : (n3->src[1] == n2 ? n3->src[0] : nullptr);
                const ggml_tensor * nw = (n6->src[0] == n5) ? n6->src[1] : (n6->src[1] == n5 ? n6->src[0] : nullptr);
                if (h && r && hs && rs && nw &&
                    ((n4->src[0] == n1 && n4->src[1] == n3) || (n4->src[0] == n3 && n4->src[1] == n1)) &&
                    n5->src[0] == n4 &&
                    n4->type == GGML_TYPE_F32 && n6->type == GGML_TYPE_F32 && nw->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(n4) && ggml_is_contiguous(n6) && ggml_is_contiguous(nw) &&
                    ggml_are_same_shape(n4, n6) && n4->ne[2] == 1 && n4->ne[3] == 1 &&
                    (n4->ne[0] % 4) == 0 && nw->ne[0] == n4->ne[0] && nw->ne[1] == 1 && nw->ne[2] == 1 && nw->ne[3] == 1 &&
                    is_vp(hb) && is_vp(hs) && is_vp(rb) && is_vp(rs) &&
                    n4->data != nw->data && n6->data != n4->data && n6->data != nw->data &&
                    fits_u32_size(n4->nb[1])) {
                    uint64_t vah=0, vahb=0, vahs=0, var=0, varb=0, vars=0, vanw=0, vares=0, vanorm=0;
                    kiln_gpu_buffer *boh=nullptr,*bohb=nullptr,*bohs=nullptr,*bor=nullptr,*borb=nullptr,*bors=nullptr,*bonw=nullptr,*bores=nullptr,*bonorm=nullptr;
                    if (resolve_tensor_va(h,  vah,    boh)   && resolve_tensor_va(hb, vahb,   bohb) &&
                        resolve_tensor_va(hs, vahs,   bohs)  && resolve_tensor_va(r,  var,    bor)  &&
                        resolve_tensor_va(rb, varb,   borb)  && resolve_tensor_va(rs, vars,   bors) &&
                        resolve_tensor_va(nw, vanw,   bonw)  && resolve_tensor_va(n4, vares,  bores) &&
                        resolve_tensor_va(n6, vanorm, bonorm)) {
                        kiln_va_range dsts[2], srcs[7];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(n4, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(n6, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(h,  srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(r,  srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(hb, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(hs, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(rb, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(rs, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(nw, srcs[ns])) ++ns;
                        bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_b ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_zaya_res_scale_norm_t ka = {};
                        ka.h_va        = vah;
                        ka.hb_va       = vahb;
                        ka.hs_va       = vahs;
                        ka.r_va        = var;
                        ka.rb_va       = varb;
                        ka.rs_va       = vars;
                        ka.norm_w_va   = vanw;
                        ka.res_dst_va  = vares;
                        ka.norm_dst_va = vanorm;
                        ka.ne0         = static_cast<uint32_t>(n4->ne[0]);
                        ka.eps         = ggml_get_op_params_f32(n5, 0);
                        ka.res_flags   = (hb->ne[0] > 1 ? 1u : 0u) | (hs->ne[0] > 1 ? 2u : 0u) |
                                         (rb->ne[0] > 1 ? 4u : 0u) | (rs->ne[0] > 1 ? 8u : 0u);
                        ka.stride_b    = static_cast<uint32_t>(n4->nb[1]);
                        kiln_gpu_buffer * bufs[9] = { boh, bohb, bohs, bor, borb, bors, bonw, bores, bonorm };
                        int rc = launch_async_locked(state, state->kernels.zaya_res_scale_rms_norm_f32,
                                                     256u, static_cast<uint32_t>(n4->ne[1]), 1u,
                                                     &ka, bufs, 9u, 4);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_RMS_NORM] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_RMS_NORM]++;
                            state->prof_op_launches[GGML_OP_RMS_NORM] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_RMS_NORM] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int di = 0; di < nd; ++di) record_dirty_range_locked(state, dsts[di]);
                        for (int si = 0; si < ns; ++si) state->read_ranges.push_back(srcs[si]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 6;
                        continue;
                    }
                }
            }

            // Pattern 1: ADD + RMS_NORM + MUL (writes BOTH add_out and norm*w in one kernel!)
            // Do not steal RMS_NORM+MUL from Pattern 0A (ZAYA Router MLP 22-node mega-kernel).
            if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
                !(i + 22 < cgraph->n_nodes &&
                  cgraph->nodes[i + 10]->op == GGML_OP_SOFT_MAX &&
                  cgraph->nodes[i + 13]->op == GGML_OP_ARGSORT) &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL }, { i, i + 2 })) {
                struct ggml_tensor * add_n = node;
                struct ggml_tensor * rms_n = cgraph->nodes[i + 1];
                struct ggml_tensor * mul_n = cgraph->nodes[i + 2];
                const struct ggml_tensor * x = add_n->src[0];
                const struct ggml_tensor * r = add_n->src[1];
                const struct ggml_tensor * w = (mul_n->src[0] == rms_n) ? mul_n->src[1]
                                             : (mul_n->src[1] == rms_n ? mul_n->src[0] : nullptr);
                if (rms_n->src[0] == add_n && x && r && w &&
                    x->type == GGML_TYPE_F32 && r->type == GGML_TYPE_F32 &&
                    add_n->type == GGML_TYPE_F32 && mul_n->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                    x->nb[0] == 4 && r->nb[0] == 4 && add_n->nb[0] == 4 && mul_n->nb[0] == 4 && w->nb[0] == 4 &&
                    ggml_are_same_shape(x, r) && ggml_are_same_shape(x, add_n) && ggml_are_same_shape(add_n, mul_n) &&
                    add_n->ne[3] == 1 && w->ne[0] == mul_n->ne[0] &&
                    (w->ne[1] == 1 || w->ne[1] == mul_n->ne[1]) &&
                    (w->ne[2] == 1 || w->ne[2] == mul_n->ne[2]) && w->ne[3] == 1 &&
                    add_n->data != w->data && mul_n->data != add_n->data && mul_n->data != w->data &&
                    fits_u32_size(x->nb[1]) && fits_u32_size(x->nb[2]) &&
                    fits_u32_size(r->nb[1]) && fits_u32_size(r->nb[2]) &&
                    fits_u32_size(add_n->nb[1]) && fits_u32_size(add_n->nb[2]) &&
                    fits_u32_size(mul_n->nb[1]) && fits_u32_size(mul_n->nb[2]) &&
                    fits_u32_size(w->nb[1]) && fits_u32_size(w->nb[2])) {
                    uint64_t vax = 0, var = 0, vaad = 0, vaw = 0, vad = 0;
                    kiln_gpu_buffer * box = nullptr, * bor = nullptr, * boad = nullptr, * bow = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(x, vax, box) && resolve_tensor_va(r, var, bor) &&
                        resolve_tensor_va(add_n, vaad, boad) && resolve_tensor_va(w, vaw, bow) &&
                        resolve_tensor_va(mul_n, vad, bod)) {
                        kiln_va_range dsts[2], srcs[3];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(add_n, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(mul_n, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(x, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(r, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(w, srcs[ns])) ++ns;
                        bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_barrier ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_rms_norm_fused_t ka = {};
                        ka.src_va     = vax;
                        ka.res_va     = var;
                        ka.add_dst_va = vaad;
                        ka.w_va       = vaw;
                        ka.dst_va     = vad;
                        ka.ne0        = static_cast<uint32_t>(mul_n->ne[0]);
                        ka.nb01       = static_cast<uint32_t>(x->nb[1]);
                        ka.nb1        = static_cast<uint32_t>(mul_n->nb[1]);
                        ka.eps        = ggml_get_op_params_f32(rms_n, 0);
                        ka.nb02       = static_cast<uint32_t>(x->nb[2]);
                        ka.nb2        = static_cast<uint32_t>(mul_n->nb[2]);
                        ka.nb_r1      = static_cast<uint32_t>(r->nb[1]);
                        ka.nb_r2      = static_cast<uint32_t>(r->nb[2]);
                        ka.nb_ad1     = static_cast<uint32_t>(add_n->nb[1]);
                        ka.nb_ad2     = static_cast<uint32_t>(add_n->nb[2]);
                        ka.nb_w1      = (w->ne[1] == 1) ? 0u : static_cast<uint32_t>(w->nb[1]);
                        ka.nb_w2      = (w->ne[2] == 1) ? 0u : static_cast<uint32_t>(w->nb[2]);
                        kiln_gpu_buffer * bufs[5] = { box, bor, boad, bow, bod };
                        int rc = launch_async_locked(state, state->kernels.rms_norm_fused_f32,
                                                     256u, static_cast<uint32_t>(mul_n->ne[1]),
                                                     static_cast<uint32_t>(mul_n->ne[2]),
                                                     &ka, bufs, 5u, 4);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_RMS_NORM] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_RMS_NORM]++;
                            state->prof_op_launches[GGML_OP_RMS_NORM] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_RMS_NORM] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 2;
                        continue;
                    }
                }
            }

            // Pattern 2A: RMS_NORM(128) + MUL(w) + UNARY(SIGMOID, z) + MUL -> rms_norm_mul_sig_d128_f32 (30x/tok on Qwen4 GDN!)
            if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SIGMOID &&
                cgraph->nodes[i + 3]->op == GGML_OP_MUL &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL }, { i + 3 })) {
                const struct ggml_tensor * rms_n  = node;
                const struct ggml_tensor * mulw_n = cgraph->nodes[i + 1];
                const struct ggml_tensor * sig_n  = cgraph->nodes[i + 2];
                const struct ggml_tensor * out_n  = cgraph->nodes[i + 3];
                const struct ggml_tensor * x = rms_n->src[0];
                const struct ggml_tensor * w = (mulw_n->src[0] == rms_n) ? mulw_n->src[1]
                                             : (mulw_n->src[1] == rms_n ? mulw_n->src[0] : nullptr);
                const struct ggml_tensor * z = sig_n->src[0];
                const bool out_ok = (out_n->src[0] == mulw_n && out_n->src[1] == sig_n) ||
                                    (out_n->src[0] == sig_n  && out_n->src[1] == mulw_n);
                if (out_ok && x && w && z &&
                    out_n->ne[0] == 128 && out_n->ne[2] == 1 && out_n->ne[3] == 1 &&
                    x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                    z->type == GGML_TYPE_F32 && out_n->type == GGML_TYPE_F32 &&
                    x->nb[0] == 4 && w->nb[0] == 4 && z->nb[0] == 4 && out_n->nb[0] == 4 &&
                    ggml_are_same_shape(x, out_n) && ggml_are_same_shape(z, out_n) &&
                    w->ne[0] == 128 && (w->ne[1] == 1 || w->ne[1] == out_n->ne[1]) &&
                    w->ne[2] == 1 && w->ne[3] == 1 && out_n->data != w->data &&
                    fits_u32_size(x->nb[1]) && fits_u32_size(w->nb[1]) &&
                    fits_u32_size(z->nb[1]) && fits_u32_size(out_n->nb[1])) {
                    uint64_t vax = 0, vaw = 0, vaz = 0, vad = 0;
                    kiln_gpu_buffer * box = nullptr, * bow = nullptr, * boz = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(x, vax, box) && resolve_tensor_va(w, vaw, bow) &&
                        resolve_tensor_va(z, vaz, boz) && resolve_tensor_va(out_n, vad, bod)) {
                        kiln_va_range dsts[1], srcs[3];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(out_n, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(x, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(w, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(z, srcs[ns])) ++ns;
                        bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_barrier ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_rms_norm_mul_sig_d128_t ka = {};
                        ka.x_va    = vax;
                        ka.w_va    = vaw;
                        ka.z_va    = vaz;
                        ka.dst_va  = vad;
                        ka.x_nb1   = static_cast<uint32_t>(x->nb[1]);
                        ka.w_nb1   = (w->ne[1] == 1) ? 0u : static_cast<uint32_t>(w->nb[1]);
                        ka.z_nb1   = static_cast<uint32_t>(z->nb[1]);
                        ka.dst_nb1 = static_cast<uint32_t>(out_n->nb[1]);
                        ka.eps     = ggml_get_op_params_f32(rms_n, 0);
                        uint64_t rn_q8_va = 0; kiln_gpu_buffer * rn_q8_bo = nullptr; uint32_t rn_q8_st = 0; int rn_q8_slot = -1;
                        const bool rn_q8_pq = state->prefer_q8_pq;
                        if (use_q4_dot4_enabled() && out_n->ne[1] == 32 && out_n->nb[1] == 512u) {
                            const bool ok_q = rn_q8_pq
                                ? alloc_q8_pq_slot_locked(state, vad, 4096u, 1u, 16384u, rn_q8_va, rn_q8_bo, rn_q8_st, rn_q8_slot)
                                : alloc_q8_1_slot_locked(state, vad, 4096u, 1u, 16384u, rn_q8_va, rn_q8_bo, rn_q8_st, rn_q8_slot);
                            if (ok_q) {
                                const uint64_t enc_va = rn_q8_pq ? (rn_q8_va | 1ULL) : rn_q8_va;
                                ka.q8_va_lo = static_cast<uint32_t>(enc_va & 0xffffffffULL);
                                ka.q8_va_hi = static_cast<uint32_t>(enc_va >> 32);
                            }
                        }
                        kiln_gpu_buffer * bufs[5] = { box, bow, boz, bod, rn_q8_bo };
                        int rc = launch_async_locked(state, state->kernels.rms_norm_mul_sig_d128_f32,
                                                     32u, static_cast<uint32_t>(out_n->ne[1]), 1u,
                                                     &ka, bufs, rn_q8_bo ? 5u : 4u, 4);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_RMS_NORM] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_RMS_NORM]++;
                            state->prof_op_launches[GGML_OP_RMS_NORM] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_RMS_NORM] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                        if (rn_q8_slot >= 0) {
                            if (rn_q8_pq) state->q8_pq_cache[rn_q8_slot].x_va = vad;
                            else          state->q8_1_cache[rn_q8_slot].x_va  = vad;
                            record_dirty_range_locked(state, kiln_va_range{ rn_q8_va, rn_q8_va + rn_q8_st });
                        }
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 3;
                        continue;
                    }
                }
            }

            // Pattern 2: RMS_NORM + MUL
            if (node->op == GGML_OP_RMS_NORM && i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL })) {
                struct ggml_tensor * rms_n = node;
                struct ggml_tensor * mul_n = cgraph->nodes[i + 1];
                const struct ggml_tensor * x = rms_n->src[0];
                const struct ggml_tensor * w = (mul_n->src[0] == rms_n) ? mul_n->src[1]
                                             : (mul_n->src[1] == rms_n ? mul_n->src[0] : nullptr);
                if (x && w &&
                    x->type == GGML_TYPE_F32 && mul_n->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                    x->nb[0] == 4 && mul_n->nb[0] == 4 && w->nb[0] == 4 &&
                    ggml_are_same_shape(x, mul_n) && x->ne[3] == 1 &&
                    w->ne[0] == mul_n->ne[0] &&
                    (w->ne[1] == 1 || w->ne[1] == mul_n->ne[1]) &&
                    (w->ne[2] == 1 || w->ne[2] == mul_n->ne[2]) && w->ne[3] == 1 &&
                    mul_n->data != w->data &&
                    fits_u32_size(x->nb[1]) && fits_u32_size(x->nb[2]) &&
                    fits_u32_size(mul_n->nb[1]) && fits_u32_size(mul_n->nb[2]) &&
                    fits_u32_size(w->nb[1]) && fits_u32_size(w->nb[2])) {
                    uint64_t vax = 0, vaw = 0, vad = 0;
                    kiln_gpu_buffer * box = nullptr, * bow = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(x, vax, box) && resolve_tensor_va(w, vaw, bow) &&
                        resolve_tensor_va(mul_n, vad, bod)) {
                        kiln_va_range dsts[1], srcs[2];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(mul_n, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(x, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(w, srcs[ns])) ++ns;
                        bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_barrier ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_rms_norm_fused_t ka = {};
                        ka.src_va = vax;
                        ka.w_va   = vaw;
                        ka.dst_va = vad;
                        ka.ne0    = static_cast<uint32_t>(mul_n->ne[0]);
                        ka.nb01   = static_cast<uint32_t>(x->nb[1]);
                        ka.nb1    = static_cast<uint32_t>(mul_n->nb[1]);
                        ka.eps    = ggml_get_op_params_f32(rms_n, 0);
                        ka.nb02   = static_cast<uint32_t>(x->nb[2]);
                        ka.nb2    = static_cast<uint32_t>(mul_n->nb[2]);
                        ka.nb_w1  = (w->ne[1] == 1) ? 0u : static_cast<uint32_t>(w->nb[1]);
                        ka.nb_w2  = (w->ne[2] == 1) ? 0u : static_cast<uint32_t>(w->nb[2]);
                        kiln_gpu_buffer * bufs[3] = { box, bow, bod };
                        int rc = launch_async_locked(state, state->kernels.rms_norm_fused_f32,
                                                     256u, static_cast<uint32_t>(mul_n->ne[1]),
                                                     static_cast<uint32_t>(mul_n->ne[2]),
                                                     &ka, bufs, 3u, 4);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_RMS_NORM] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_RMS_NORM]++;
                            state->prof_op_launches[GGML_OP_RMS_NORM] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_RMS_NORM] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 1;
                        continue;
                    }
                }
            }

            // Pattern 3: KDA_STEP + VIEW... + CPY (write final recurrent state directly into cache!)
            if (node->op == GGML_OP_KDA_STEP && i + 1 < cgraph->n_nodes) {
                int k_cpy = -1;
                for (int k = i + 1; k < cgraph->n_nodes && k - i < 16; ++k) {
                    const enum ggml_op op_k = cgraph->nodes[k]->op;
                    if (op_k == GGML_OP_VIEW || op_k == GGML_OP_RESHAPE || op_k == GGML_OP_NONE) continue;
                    if (op_k == GGML_OP_CPY) k_cpy = k;
                    break;
                }
                if (k_cpy > i) {
                    const struct ggml_tensor * cand   = cgraph->nodes[k_cpy];
                    const struct ggml_tensor * src_st = cand->src[0];
                    const struct ggml_tensor * cd     = cand->src[1];
                    const struct ggml_tensor * s_in   = node->src[0];
                    const struct ggml_tensor * q_in   = node->src[1];
                    const int32_t op_flags = ggml_get_op_params_i32(node, 4);
                    const int64_t T_kda = q_in ? q_in->ne[2] : 0;
                    const bool kda_f16_fuse = (cd && s_in && cd->type == GGML_TYPE_F16 && s_in->type == GGML_TYPE_F16 &&
                                               s_in->ne[0] == 128 && s_in->ne[1] == 128 &&
                                               state->kernels.kda_step_reg128_f16s >= 0 &&
                                               ggml_get_op_params_f32(node, 3) == 0.0f &&
                                               node->src[4] && node->src[4]->ne[0] == 1);
                    if (src_st && cd && s_in && q_in &&
                        (cd->type == GGML_TYPE_F32 || kda_f16_fuse) && ggml_is_contiguous(src_st) && ggml_is_contiguous(cd) &&
                        (T_kda == 1 || (op_flags & 2))) {
                        const struct ggml_tensor * base = src_st;
                        size_t st_offs = 0;
                        for (int hop = 0; hop < 4 && base && base != node; ++hop) {
                            st_offs += base->view_offs;
                            base = base->view_src;
                        }
                        const size_t out_bytes = static_cast<size_t>(s_in->ne[0] * s_in->ne[2] * T_kda * s_in->ne[3]) * sizeof(float);
                        const int64_t st_elems = s_in->ne[0] * s_in->ne[1] * s_in->ne[2] * s_in->ne[3];
                        bool safe = (base == node && st_offs == out_bytes &&
                                     ggml_nelements(src_st) == st_elems && ggml_nelements(cd) == st_elems);
                        if (safe) {
                            for (int m = k_cpy + 1; m < cgraph->n_nodes && safe; ++m) {
                                const struct ggml_tensor * mn = cgraph->nodes[m];
                                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                    const struct ggml_tensor * ms = mn->src[s];
                                    if (!ms) continue;
                                    if (ms == src_st) { safe = false; break; }
                                    if (ms == node && !(mn->op == GGML_OP_VIEW && mn->view_offs < out_bytes)) {
                                        safe = false; break;
                                    }
                                    if (ms->view_src == node && ms->view_offs >= out_bytes) {
                                        safe = false; break;
                                    }
                                }
                            }
                        }
                        uint64_t vacd = 0;
                        kiln_gpu_buffer * bocd = nullptr;
                        if (safe && resolve_tensor_va(cd, vacd, bocd)) {
                            kiln_va_range dsts[2], srcs[GGML_MAX_SRC];
                            int nd = 0, ns = 0;
                            if (resolve_tensor_va_range(node, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(cd, dsts[nd])) ++nd;
                            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                if (node->src[s] && resolve_tensor_va_range(node->src[s], srcs[ns])) ++ns;
                            }
                            bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                            state->cur_barrier = need_barrier ? 1 : 0;
                            state->cur_issued_barrier = false;
                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                            std::chrono::steady_clock::time_point t0;
                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                            enum ggml_status st = launch_kda_step_locked(state, node, vacd, bocd, 0, nullptr, kda_f16_fuse);
                            if (st != GGML_STATUS_SUCCESS) { ensure_idle_locked(state); return st; }
                            if (profile_ops) {
                                (void) kiln_gpu_flush(state->gpu);
                                ensure_idle_locked(state);
                                state->prof_op_ns[GGML_OP_KDA_STEP] += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                            }
                            if (collect_stats || profile_ops) {
                                state->prof_op_nodes[GGML_OP_KDA_STEP]++;
                                state->prof_op_launches[GGML_OP_KDA_STEP] += (state->prof_launches - lb);
                                state->prof_op_barriers[GGML_OP_KDA_STEP] += (state->prof_barriers - bb);
                            }
                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                            for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                            for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                            i = k_cpy;
                            continue;
                        }
                    } else if (src_st && cd && s_in && q_in &&
                               cd->type == GGML_TYPE_F32 && ggml_is_contiguous(src_st) && ggml_is_contiguous(cd) &&
                               T_kda > 1 && (op_flags & 2) == 0 &&
                               s_in->ne[0] == 128 && s_in->ne[1] == 128 && s_in->ne[3] == 1 &&
                               s_in->type == GGML_TYPE_F32 &&
                               ggml_get_op_params_f32(node, 3) == 0.0f &&
                               node->src[4] && node->src[4]->ne[0] == 1) {
                        // MTP all_states fusion: KDA_STEP + VIEW... + CPY(snaps -> cd1) + VIEW... + CPY(st_final -> cd2)
                        int k_cpy2 = -1;
                        for (int k = k_cpy + 1; k < cgraph->n_nodes && k - k_cpy < 16; ++k) {
                            const enum ggml_op op_k = cgraph->nodes[k]->op;
                            if (op_k == GGML_OP_VIEW || op_k == GGML_OP_RESHAPE || op_k == GGML_OP_NONE) continue;
                            if (op_k == GGML_OP_CPY) k_cpy2 = k;
                            break;
                        }
                        if (k_cpy2 > k_cpy) {
                            const struct ggml_tensor * cand2   = cgraph->nodes[k_cpy2];
                            const struct ggml_tensor * src_st2 = cand2->src[0];
                            const struct ggml_tensor * cd2     = cand2->src[1];
                            if (src_st2 && cd2 && cd2->type == GGML_TYPE_F32 &&
                                ggml_is_contiguous(src_st2) && ggml_is_contiguous(cd2)) {
                                auto resolve_view = [&](const struct ggml_tensor * t, size_t & offs) -> const struct ggml_tensor * {
                                    const struct ggml_tensor * b = t;
                                    offs = 0;
                                    for (int hop = 0; hop < 4 && b && b != node; ++hop) {
                                        offs += b->view_offs;
                                        b = b->view_src;
                                    }
                                    return b;
                                };
                                size_t offs1 = 0, offs2 = 0;
                                const struct ggml_tensor * b1 = resolve_view(src_st,  offs1);
                                const struct ggml_tensor * b2 = resolve_view(src_st2, offs2);
                                const size_t out_bytes   = static_cast<size_t>(s_in->ne[0] * s_in->ne[2] * T_kda * s_in->ne[3]) * sizeof(float);
                                const int64_t st_elems   = s_in->ne[0] * s_in->ne[1] * s_in->ne[2] * s_in->ne[3];
                                const size_t st_bytes    = static_cast<size_t>(st_elems) * sizeof(float);
                                const int64_t snap_elems = (T_kda - 1) * st_elems;
                                bool safe = (b1 == node && offs1 == out_bytes &&
                                             ggml_nelements(src_st) == snap_elems && ggml_nelements(cd) == snap_elems &&
                                             b2 == node && offs2 == out_bytes + static_cast<size_t>(T_kda - 1) * st_bytes &&
                                             ggml_nelements(src_st2) == st_elems && ggml_nelements(cd2) == st_elems);
                                if (safe) {
                                    for (int m = k_cpy2 + 1; m < cgraph->n_nodes && safe; ++m) {
                                        const struct ggml_tensor * mn = cgraph->nodes[m];
                                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                            const struct ggml_tensor * ms = mn->src[s];
                                            if (!ms) continue;
                                            if (ms == src_st || ms == src_st2) { safe = false; break; }
                                            if (ms == node && !(mn->op == GGML_OP_VIEW && mn->view_offs < out_bytes)) {
                                                safe = false; break;
                                            }
                                            if (ms->view_src == node && ms->view_offs >= out_bytes) {
                                                safe = false; break;
                                            }
                                        }
                                    }
                                }
                                uint64_t vacd1 = 0, vacd2 = 0;
                                kiln_gpu_buffer * bocd1 = nullptr, * bocd2 = nullptr;
                                if (safe && resolve_tensor_va(cd, vacd1, bocd1) && resolve_tensor_va(cd2, vacd2, bocd2)) {
                                    kiln_va_range dsts[3], srcs[GGML_MAX_SRC];
                                    int nd = 0, ns = 0;
                                    if (resolve_tensor_va_range(node, dsts[nd])) ++nd;
                                    if (resolve_tensor_va_range(cd,   dsts[nd])) ++nd;
                                    if (resolve_tensor_va_range(cd2,  dsts[nd])) ++nd;
                                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                        if (node->src[s] && resolve_tensor_va_range(node->src[s], srcs[ns])) ++ns;
                                    }
                                    bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                                    state->cur_barrier = need_barrier ? 1 : 0;
                                    state->cur_issued_barrier = false;
                                    const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                                    std::chrono::steady_clock::time_point t0;
                                    if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                                    enum ggml_status st = launch_kda_step_locked(state, node, vacd1, bocd1, vacd2, bocd2);
                                    if (st != GGML_STATUS_SUCCESS) { ensure_idle_locked(state); return st; }
                                    if (profile_ops) {
                                        (void) kiln_gpu_flush(state->gpu);
                                        ensure_idle_locked(state);
                                        state->prof_op_ns[GGML_OP_KDA_STEP] += static_cast<uint64_t>(
                                            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                                    }
                                    if (collect_stats || profile_ops) {
                                        state->prof_op_nodes[GGML_OP_KDA_STEP]++;
                                        state->prof_op_launches[GGML_OP_KDA_STEP] += (state->prof_launches - lb);
                                        state->prof_op_barriers[GGML_OP_KDA_STEP] += (state->prof_barriers - bb);
                                    }
                                    if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                                    for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                                    for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                                    if (sync_op && state->pending_async) ensure_idle_locked(state);
                                    i = k_cpy2;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // Pattern 4: ROPE + VIEW + SET_ROWS (single fused kernel writing directly into KV cache!)
            if (node->op == GGML_OP_ROPE && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_VIEW &&
                cgraph->nodes[i + 2]->op == GGML_OP_SET_ROWS &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, { i + 2 })) {
                const struct ggml_tensor * rope_n = node;
                const struct ggml_tensor * view_n = cgraph->nodes[i + 1];
                const struct ggml_tensor * sr_n   = cgraph->nodes[i + 2];
                if (view_n->view_src == rope_n && view_n->view_offs == 0 &&
                    sr_n->src[0] == view_n && sr_n->src[1] &&
                    rope_n->ne[3] == 1 && sr_n->ne[2] == 1 && sr_n->ne[3] == 1 &&
                    ggml_is_contiguous(view_n) &&
                    view_n->ne[0] == rope_n->ne[0] * rope_n->ne[1] &&
                    view_n->ne[1] == rope_n->ne[2] && view_n->ne[2] == 1 && view_n->ne[3] == 1 &&
                    map_set_rows_type(sr_n->type) >= 0 &&
                    fits_u32_size(sr_n->nb[1]) && fits_u32_size(sr_n->src[1]->nb[0])) {
                    kiln_va_range dsts[1], srcs[4];
                    int nd = 0, ns = 0;
                    if (resolve_tensor_va_range(sr_n, dsts[nd])) ++nd;
                    if (resolve_tensor_va_range(rope_n->src[0], srcs[ns])) ++ns;
                    if (resolve_tensor_va_range(rope_n->src[1], srcs[ns])) ++ns;
                    if (rope_n->src[2] && resolve_tensor_va_range(rope_n->src[2], srcs[ns])) ++ns;
                    if (resolve_tensor_va_range(sr_n->src[1], srcs[ns])) ++ns;
                    bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                    state->cur_barrier = need_barrier ? 1 : 0;
                    state->cur_issued_barrier = false;
                    const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                    std::chrono::steady_clock::time_point t0;
                    if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                    enum ggml_status st = launch_rope_fused_locked(state, rope_n, sr_n);
                    if (st != GGML_STATUS_SUCCESS) { ensure_idle_locked(state); return st; }
                    if (profile_ops) {
                        (void) kiln_gpu_flush(state->gpu);
                        ensure_idle_locked(state);
                        state->prof_op_ns[GGML_OP_ROPE] += static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                    }
                    if (collect_stats || profile_ops) {
                        state->prof_op_nodes[GGML_OP_ROPE]++;
                        state->prof_op_launches[GGML_OP_ROPE] += (state->prof_launches - lb);
                        state->prof_op_barriers[GGML_OP_ROPE] += (state->prof_barriers - bb);
                    }
                    if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                    for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                    for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                    if (sync_op && state->pending_async) ensure_idle_locked(state);
                    i += 2;
                    continue;
                }
            }

            // Pattern 5: MUL_MAT(gate) + MUL_MAT(up) + GLU(SWIGLU) for decode F32 / Q8_0
            if (node->op == GGML_OP_MUL_MAT && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
                cgraph->nodes[i + 2]->op == GGML_OP_GLU &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, { i + 2 })) {
                const struct ggml_tensor * m0  = node;
                const struct ggml_tensor * m1  = cgraph->nodes[i + 1];
                const struct ggml_tensor * glu = cgraph->nodes[i + 2];
                const enum ggml_glu_op gop = ggml_get_glu_op(glu);
                const int32_t swapped      = ggml_get_op_params_i32(glu, 1);
                if (gop == GGML_GLU_OP_SWIGLU &&
                    ((glu->src[0] == m0 && glu->src[1] == m1) || (glu->src[0] == m1 && glu->src[1] == m0))) {
                    const struct ggml_tensor * m_gate = swapped ? glu->src[1] : glu->src[0];
                    const struct ggml_tensor * m_up   = swapped ? glu->src[0] : glu->src[1];
                    const struct ggml_tensor * wg = m_gate->src[0];
                    const struct ggml_tensor * wu = m_up->src[0];
                    const struct ggml_tensor * x  = m_gate->src[1];
                    const bool type_ok = (wg->type == GGML_TYPE_F32 || wg->type == GGML_TYPE_Q8_0 || wg->type == GGML_TYPE_Q6_K || (wg->type == GGML_TYPE_Q4_K && (wg->ne[0] % 256) == 0) || (wg->type == GGML_TYPE_PQ4_1 && (wg->ne[0] % 128) == 0));
                    if (type_ok && wu->type == wg->type && x == m_up->src[1] &&
                        x->type == GGML_TYPE_F32 && glu->type == GGML_TYPE_F32 &&
                        ggml_are_same_shape(wg, wu) && ggml_are_same_shape(m0, m1) && ggml_are_same_shape(m0, glu) &&
                        (glu->ne[1] <= 2 || (wg->type == GGML_TYPE_Q6_K && glu->ne[1] <= 5)) && glu->ne[2] == 1 && glu->ne[3] == 1 &&
                        wg->ne[2] == 1 && wg->ne[3] == 1 &&
                        fits_u32_size(wg->nb[1]) && fits_u32_size(wu->nb[1]) &&
                        fits_u32_size(x->nb[1]) && fits_u32_size(glu->nb[1])) {
                        uint64_t vag = 0, vau = 0, vax = 0, vad = 0;
                        kiln_gpu_buffer * bog = nullptr, * bou = nullptr, * box = nullptr, * bod = nullptr;
                        if (resolve_tensor_va(wg, vag, bog) && resolve_tensor_va(wu, vau, bou) &&
                            resolve_tensor_va(x, vax, box) && resolve_tensor_va(glu, vad, bod)) {
                            kiln_va_range dsts[1], srcs[3];
                            int nd = 0, ns = 0;
                            if (resolve_tensor_va_range(glu, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(wg, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(wu, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(x, srcs[ns])) ++ns;
                            bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                            state->cur_barrier = need_barrier ? 1 : 0;
                            state->cur_issued_barrier = false;
                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                            std::chrono::steady_clock::time_point t0;
                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                            ggml_kiln::ka_mul_mat_glu_t ka = {};
                            ka.gate_va = vag;
                            ka.up_va   = vau;
                            ka.src1_va = vax;
                            ka.dst_va  = vad;
                            ka.K       = (wg->type == GGML_TYPE_Q8_0) ? static_cast<uint32_t>(wg->ne[0] / 32)
                                       : (wg->type == GGML_TYPE_PQ4_1) ? static_cast<uint32_t>(wg->ne[0] / 128)
                                       : (wg->type == GGML_TYPE_Q6_K || wg->type == GGML_TYPE_Q4_K) ? static_cast<uint32_t>(wg->ne[0] / 256)
                                                                      : static_cast<uint32_t>(wg->ne[0]);
                            ka.N       = static_cast<uint32_t>(glu->ne[0]);
                            ka.nb_g1   = static_cast<uint32_t>(wg->nb[1]);
                            ka.nb_u1   = static_cast<uint32_t>(wu->nb[1]);
                            ka.nb11    = static_cast<uint32_t>(x->nb[1]);
                            ka.nb1     = static_cast<uint32_t>(glu->nb[1]);
                            kiln_gpu_buffer * bufs[4] = { bog, bou, box, bod };
                            int rc = 0;
                            if (wg->type == GGML_TYPE_Q6_K && glu->ne[1] >= 2 && glu->ne[1] <= 5) {
                                ka.K |= (static_cast<uint32_t>(glu->ne[1]) << 16);
                                const int glu_kidx = (glu->ne[1] == 3)
                                    ? state->kernels.mul_mat_glu_q6_K_m3
                                    : state->kernels.mul_mat_glu_q6_K_m5;
                                rc = launch_async_locked(state, glu_kidx, 128u,
                                                         div_ceil_u32(ka.N, 4u), 1u,
                                                         &ka, bufs, 4u, 4);
                            } else if (wg->type == GGML_TYPE_PQ4_1) {
                                uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                                if (!ensure_q8_pq_locked(state, vax, box, static_cast<uint32_t>(wg->ne[0]), static_cast<uint32_t>(glu->ne[1]),
                                                         static_cast<uint32_t>(x->nb[1]), q8_va, q8_bo, q8_st)) {
                                    ensure_idle_locked(state); return GGML_STATUS_FAILED;
                                }
                                ka.src1_va = q8_va;
                                ka.nb11    = q8_st;
                                bufs[2]    = q8_bo;
                                rc = launch_async_locked(state, state->kernels.mul_mat_glu_pq4_1_q8, 128u,
                                                         div_ceil_u32(ka.N, 4u),
                                                         static_cast<uint32_t>(glu->ne[1]),
                                                         &ka, bufs, 4u, 4);
                            } else if (wg->type == GGML_TYPE_Q4_K) {
                                int glu_q4_kidx = state->kernels.mul_mat_glu_q4_K;
                                if (use_q4_dot4_enabled() && glu->ne[1] == 1) {
                                    uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                                    if (ensure_q8_1_locked(state, vax, box, static_cast<uint32_t>(wg->ne[0]), 1u,
                                                           static_cast<uint32_t>(x->nb[1]), q8_va, q8_bo, q8_st)) {
                                        ka.src1_va = q8_va;
                                        ka.nb11    = q8_st;
                                        bufs[2]    = q8_bo;
                                        glu_q4_kidx = state->kernels.mul_mat_glu_q4_K_q8;
                                    }
                                }
                                rc = launch_async_locked(state, glu_q4_kidx, 128u,
                                                         div_ceil_u32(ka.N, 4u),
                                                         static_cast<uint32_t>(glu->ne[1]),
                                                         &ka, bufs, 4u, 4);
                            } else {
                                const int kidx = (wg->type == GGML_TYPE_Q8_0) ? state->kernels.mul_mat_glu_q8_0
                                               : (wg->type == GGML_TYPE_Q6_K) ? state->kernels.mul_mat_glu_q6_K
                                                                              : state->kernels.mul_mat_glu_f32;
                                rc = launch_async_locked(state, kidx, 128u,
                                                         div_ceil_u32(ka.N, 2u),
                                                         static_cast<uint32_t>(glu->ne[1]),
                                                         &ka, bufs, 4u, 4);
                            }
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                            if (profile_ops) {
                                (void) kiln_gpu_flush(state->gpu);
                                ensure_idle_locked(state);
                                state->prof_op_ns[GGML_OP_MUL_MAT] += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                            }
                            if (collect_stats || profile_ops) {
                                state->prof_op_nodes[GGML_OP_MUL_MAT]++;
                                state->prof_op_launches[GGML_OP_MUL_MAT] += (state->prof_launches - lb);
                                state->prof_op_barriers[GGML_OP_MUL_MAT] += (state->prof_barriers - bb);
                            }
                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                            for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                            for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                            i += 2;
                            continue;
                        }
                    }
                }
            }

            // Pattern 6: MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU(SWIGLU) for MoE Q8_0
            if (node->op == GGML_OP_MUL_MAT_ID && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID &&
                cgraph->nodes[i + 2]->op == GGML_OP_GLU &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU }, { i + 2 })) {
                const struct ggml_tensor * m0  = node;
                const struct ggml_tensor * m1  = cgraph->nodes[i + 1];
                const struct ggml_tensor * glu = cgraph->nodes[i + 2];
                const enum ggml_glu_op gop = ggml_get_glu_op(glu);
                const int32_t swapped      = ggml_get_op_params_i32(glu, 1);
                if (gop == GGML_GLU_OP_SWIGLU &&
                    ((glu->src[0] == m0 && glu->src[1] == m1) || (glu->src[0] == m1 && glu->src[1] == m0))) {
                    const struct ggml_tensor * m_gate = swapped ? glu->src[1] : glu->src[0];
                    const struct ggml_tensor * m_up   = swapped ? glu->src[0] : glu->src[1];
                    const struct ggml_tensor * wg  = m_gate->src[0];
                    const struct ggml_tensor * wu  = m_up->src[0];
                    const struct ggml_tensor * x   = m_gate->src[1];
                    const struct ggml_tensor * ids = m_gate->src[2];
                    if ((wg->type == GGML_TYPE_Q8_0 || wg->type == GGML_TYPE_Q4_K) && wu->type == wg->type &&
                        x == m_up->src[1] && ids == m_up->src[2] &&
                        x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && glu->type == GGML_TYPE_F32 &&
                        ggml_are_same_shape(wg, wu) && ggml_are_same_shape(m0, m1) && ggml_are_same_shape(m0, glu) &&
                        glu->ne[2] < 8 && glu->ne[3] == 1 &&
                        fits_u32_size(wg->nb[1]) && fits_u32_size(wg->nb[2]) &&
                        fits_u32_size(wu->nb[1]) && fits_u32_size(wu->nb[2]) &&
                        fits_u32_size(x->nb[1]) && fits_u32_size(x->nb[2]) &&
                        fits_u32_size(ids->nb[0]) && fits_u32_size(ids->nb[1]) &&
                        fits_u32_size(glu->nb[1]) && fits_u32_size(glu->nb[2])) {
                        uint64_t vag = 0, vau = 0, vax = 0, vai = 0, vad = 0;
                        kiln_gpu_buffer * bog = nullptr, * bou = nullptr, * box = nullptr, * boi = nullptr, * bod = nullptr;
                        if (resolve_tensor_va(wg, vag, bog) && resolve_tensor_va(wu, vau, bou) &&
                            resolve_tensor_va(x, vax, box) && resolve_tensor_va(ids, vai, boi) &&
                            resolve_tensor_va(glu, vad, bod)) {
                            kiln_va_range dsts[1], srcs[4];
                            int nd = 0, ns = 0;
                            if (resolve_tensor_va_range(glu, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(wg, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(wu, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(x, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(ids, srcs[ns])) ++ns;
                            bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                            state->cur_barrier = need_barrier ? 1 : 0;
                            state->cur_issued_barrier = false;
                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                            std::chrono::steady_clock::time_point t0;
                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                            ggml_kiln::ka_mul_mat_id_glu_t ka = {};
                            ka.gate_va  = vag;
                            ka.up_va    = vau;
                            ka.src1_va  = vax;
                            ka.ids_va   = vai;
                            ka.dst_va   = vad;
                            const bool is_q4k = (wg->type == GGML_TYPE_Q4_K);
                            ka.K        = static_cast<uint32_t>(wg->ne[0] / (is_q4k ? 256 : 32));
                            ka.N        = static_cast<uint32_t>(glu->ne[0]);
                            ka.n_expert = static_cast<uint32_t>(wg->ne[2]);
                            ka.n_x      = static_cast<uint32_t>(x->ne[1]);
                            ka.nb_g1    = static_cast<uint32_t>(wg->nb[1]);
                            ka.nb_g2    = static_cast<uint32_t>(wg->nb[2]);
                            ka.nb_u1    = static_cast<uint32_t>(wu->nb[1]);
                            ka.nb_u2    = static_cast<uint32_t>(wu->nb[2]);
                            ka.nb11     = static_cast<uint32_t>(x->nb[1]);
                            ka.nb12     = static_cast<uint32_t>(x->nb[2]);
                            ka.ids_nb0  = static_cast<uint32_t>(ids->nb[0]);
                            ka.ids_nb1  = static_cast<uint32_t>(ids->nb[1]);
                            ka.dst_nb1  = static_cast<uint32_t>(glu->nb[1]);
                            ka.dst_nb2  = static_cast<uint32_t>(glu->nb[2]);
                            kiln_gpu_buffer * bufs[5] = { bog, bou, box, boi, bod };
                            const int id_glu_k = is_q4k ? state->kernels.mul_mat_id_glu_w32_q4_K
                                                        : state->kernels.mul_mat_id_glu_q8_0;
                            const uint32_t id_glu_gx = is_q4k ? div_ceil_u32(ka.N, 8u)
                                                              : div_ceil_u32(ka.N, 2u);
                            int rc = launch_async_locked(state, id_glu_k, 128u,
                                                         id_glu_gx,
                                                         static_cast<uint32_t>(glu->ne[1]),
                                                         &ka, bufs, 5u, 4,
                                                         static_cast<uint32_t>(glu->ne[2]));
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                            if (profile_ops) {
                                (void) kiln_gpu_flush(state->gpu);
                                ensure_idle_locked(state);
                                state->prof_op_ns[GGML_OP_MUL_MAT_ID] += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                            }
                            if (collect_stats || profile_ops) {
                                state->prof_op_nodes[GGML_OP_MUL_MAT_ID]++;
                                state->prof_op_launches[GGML_OP_MUL_MAT_ID] += (state->prof_launches - lb);
                                state->prof_op_barriers[GGML_OP_MUL_MAT_ID] += (state->prof_barriers - bb);
                            }
                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                            for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                            for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                            i += 2;
                            continue;
                        }
                    }
                }
            }

            // Pattern 7A: MUL_MAT(Q8_0, N<=256, M<=8) + SCALE(bias==0) + UNARY(SILU) -> mul_mat_vec1_q8_0 fused!
            // Eliminates 81 scale_f32 launches + 81 barriers/tok on Qwen4 hc_*_down!
            if (node->op == GGML_OP_MUL_MAT && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
                cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SILU &&
                ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY })) {
                const struct ggml_tensor * w_t  = node->src[0];
                const struct ggml_tensor * x_t  = node->src[1];
                const struct ggml_tensor * sc_n = cgraph->nodes[i + 1];
                const struct ggml_tensor * un_n = cgraph->nodes[i + 2];
                const float sc_v = ggml_get_op_params_f32(sc_n, 0);
                const float sb_v = ggml_get_op_params_f32(sc_n, 1);
                uint32_t sc_bits = 0u;
                std::memcpy(&sc_bits, &sc_v, sizeof(sc_bits));
                if (w_t && x_t && (w_t->type == GGML_TYPE_Q8_0 || (w_t->type == GGML_TYPE_Q4_K && (w_t->ne[0] % 256) == 0) || (w_t->type == GGML_TYPE_PQ4_1 && (w_t->ne[0] % 128) == 0)) && x_t->type == GGML_TYPE_F32 &&
                    sc_n->src[0] == node && un_n->src[0] == sc_n && un_n->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(un_n) && ggml_are_same_shape(node, un_n) &&
                    node->ne[0] <= 256 && node->ne[1] >= 1 && node->ne[1] <= 8 &&
                    node->ne[2] == 1 && node->ne[3] == 1 && (w_t->ne[0] % 32) == 0 &&
                    sb_v == 0.0f && sc_bits != 0u &&
                    fits_u32_size(w_t->nb[1]) && fits_u32_size(x_t->nb[1]) && fits_u32_size(un_n->nb[1])) {
                    uint64_t vaw = 0, vax = 0, vad = 0;
                    kiln_gpu_buffer * bow = nullptr, * box = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(w_t, vaw, bow) && resolve_tensor_va(x_t, vax, box) &&
                        resolve_tensor_va(un_n, vad, bod)) {
                        kiln_va_range dsts[1], srcs[2];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(un_n, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(w_t, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(x_t, srcs[ns])) ++ns;
                        bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_barrier ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_mul_mat_vec4_t ka = {};
                        ka.src0_va = vaw;
                        ka.src1_va = vax;
                        ka.dst_va  = vad;
                        ka.K       = static_cast<uint32_t>(w_t->ne[0] / (w_t->type == GGML_TYPE_Q4_K ? 256 : (w_t->type == GGML_TYPE_PQ4_1 ? 128 : 32)));
                        ka.N       = static_cast<uint32_t>(node->ne[0]);
                        ka.nb01    = static_cast<uint32_t>(w_t->nb[1]);
                        ka.nb11    = static_cast<uint32_t>(x_t->nb[1]);
                        ka.nb1     = static_cast<uint32_t>(un_n->nb[1]);
                        ka.r2      = 1u;
                        kiln_gpu_buffer * bufs[3] = { bow, box, bod };
                        int rc = 0;
                        if (w_t->type == GGML_TYPE_PQ4_1) {
                            ka.pad = sc_bits;
                            uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                            if (!ensure_q8_pq_locked(state, vax, box, static_cast<uint32_t>(w_t->ne[0]), static_cast<uint32_t>(node->ne[1]),
                                                     static_cast<uint32_t>(x_t->nb[1]), q8_va, q8_bo, q8_st)) {
                                ensure_idle_locked(state); return GGML_STATUS_FAILED;
                            }
                            ka.src1_va = q8_va;
                            ka.nb11    = q8_st;
                            bufs[1]    = q8_bo;
                            rc = launch_async_locked(state, state->kernels.mul_mat_vec1_pq4_1_q8, 128u, ka.N, static_cast<uint32_t>(node->ne[1]), &ka, bufs, 3u, 4, 1u);
                        } else if (w_t->type == GGML_TYPE_Q4_K) {
                            ka.pad = sc_bits;
                            int hcd_kidx = state->kernels.mul_mat_vec1_q4_K;
                            if (use_q4_dot4_enabled() && node->ne[1] == 1) {
                                uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                                if (ensure_q8_1_locked(state, vax, box, static_cast<uint32_t>(w_t->ne[0]), 1u,
                                                       static_cast<uint32_t>(x_t->nb[1]), q8_va, q8_bo, q8_st)) {
                                    ka.src1_va = q8_va;
                                    ka.nb11    = q8_st;
                                    bufs[1]    = q8_bo;
                                    hcd_kidx   = state->kernels.mul_mat_vec1_q4_K_q8;
                                }
                            }
                            const uint32_t hcd_wg = (hcd_kidx == state->kernels.mul_mat_w32_q4_K_q8_r2_w1) ? 32u : 128u;
                            const uint32_t hcd_gx = (hcd_kidx == state->kernels.mul_mat_w32_q4_K_q8_r2_w1) ? (ka.N / 2u) : ka.N;
                            rc = launch_async_locked(state, hcd_kidx, hcd_wg, hcd_gx, static_cast<uint32_t>(node->ne[1]), &ka, bufs, 3u, 4, 1u);
                        } else if (node->ne[1] >= 2 && node->ne[1] <= 5) {
                            ka.pad  = static_cast<uint32_t>(node->ne[1]) | 0x100u; // M + fused scale+silu!
                            ka.nb02 = sc_bits;
                            rc = launch_async_locked(state, state->kernels.mul_mat_vec1_q8_0_m5,
                                                     128u, ka.N, 1u,
                                                     &ka, bufs, 3u, 4, 1u);
                        } else {
                            ka.pad = sc_bits; // fuse scale + silu in epilogue!
                            rc = launch_async_locked(state, state->kernels.mul_mat_vec1_q8_0,
                                                     128u, ka.N, static_cast<uint32_t>(node->ne[1]),
                                                     &ka, bufs, 3u, 4, 1u);
                        }
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_MUL_MAT] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_MUL_MAT]++;
                            state->prof_op_launches[GGML_OP_MUL_MAT] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_MUL_MAT] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 2;
                        continue;
                    }
                }
            }

            // Pattern 7B: HC_UP_GATE_MEAN = MUL_MAT(w_up Q8_0 [256, 4*n_embd], lo) + SIGMOID + MUL(xn) + RESHAPE + DSV4_MOE_WSUM
            // Eliminates 81 hc_gate_mean_f32 launches + 81 barriers + 5.3 MB gl DRAM traffic/tok on Qwen4!
            if (node->op == GGML_OP_MUL_MAT && i + 4 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE &&
                cgraph->nodes[i + 4]->op == GGML_OP_DSV4_MOE_WSUM &&
                ggml_can_fuse_subgraph(cgraph, i,
                    { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_DSV4_MOE_WSUM },
                    { i + 4 })) {
                const struct ggml_tensor * n0 = cgraph->nodes[i + 0];
                const struct ggml_tensor * n1 = cgraph->nodes[i + 1];
                const struct ggml_tensor * n2 = cgraph->nodes[i + 2];
                const struct ggml_tensor * n3 = cgraph->nodes[i + 3];
                const struct ggml_tensor * n4 = cgraph->nodes[i + 4];
                const struct ggml_tensor * w_up = n0->src[0];
                const struct ggml_tensor * lo   = n0->src[1];
                const struct ggml_tensor * xn   = (n2->src[0] == n1) ? n2->src[1] : (n2->src[1] == n1 ? n2->src[0] : nullptr);
                const struct ggml_tensor * w    = n4->src[1];
                const int64_t n_embd = n3->ne[0], hc = n3->ne[1], nt = n3->ne[2];
                if (w_up && lo && xn && w &&
                    (w_up->type == GGML_TYPE_Q8_0 || w_up->type == GGML_TYPE_Q4_K || (w_up->type == GGML_TYPE_PQ4_1 && (n_embd % 16) == 0)) && w_up->ne[0] == 256 &&
                    w_up->ne[2] == 1 && w_up->ne[3] == 1 &&
                    lo->type == GGML_TYPE_F32 && lo->ne[0] == 256 &&
                    lo->ne[1] == nt && nt >= 1 && nt <= 8 && lo->ne[2] == 1 && lo->ne[3] == 1 &&
                    n1->src[0] == n0 && n3->src[0] == n2 && n4->src[0] == n3 &&
                    hc == 4 && n_embd > 0 && (n_embd % 2) == 0 && n3->ne[3] == 1 &&
                    n0->ne[0] == n_embd * 4 && n0->ne[1] == nt && n0->ne[2] == 1 && n0->ne[3] == 1 &&
                    xn->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && n4->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(w_up) && ggml_is_contiguous(lo) &&
                    ggml_is_contiguous(xn) && ggml_is_contiguous(w) && ggml_is_contiguous(n4) &&
                    ggml_are_same_shape(n0, xn) && ggml_nelements(w) == hc * nt &&
                    n4->ne[0] == n_embd && n4->ne[1] == nt && n4->ne[2] == 1 && n4->ne[3] == 1 &&
                    n4->data != xn->data && n4->data != lo->data && n4->data != w->data &&
                    fits_u32_size(w_up->nb[1]) && fits_u32_size(lo->nb[1]) &&
                    fits_u32_size(xn->nb[1]) && fits_u32_size(n4->nb[1])) {
                    uint64_t vawu = 0, valo = 0, vaxn = 0, vaw = 0, vad = 0;
                    kiln_gpu_buffer * bowu = nullptr, * bolo = nullptr, * boxn = nullptr, * bow = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(w_up, vawu, bowu) && resolve_tensor_va(lo, valo, bolo) &&
                        resolve_tensor_va(xn, vaxn, boxn) && resolve_tensor_va(w, vaw, bow) &&
                        resolve_tensor_va(n4, vad, bod)) {
                        kiln_va_range dsts[1], srcs[4];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(n4, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(w_up, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(lo, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(xn, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(w, srcs[ns])) ++ns;
                        bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_barrier ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_hc_up_gate_mean_t ka = {};
                        ka.w_up_va = vawu;
                        ka.lo_va   = valo;
                        ka.xn_va   = vaxn;
                        ka.w_va    = vaw;
                        ka.dst_va  = vad;
                        ka.n_embd  = static_cast<uint32_t>(n_embd);
                        ka.nb01    = static_cast<uint32_t>(w_up->nb[1]);
                        ka.lo_nb1  = static_cast<uint32_t>(lo->nb[1]);
                        ka.xn_nb1  = static_cast<uint32_t>(xn->nb[1]);
                        ka.dst_nb1 = static_cast<uint32_t>(n4->nb[1]);
                        ka.w_nb1   = static_cast<uint32_t>(hc * sizeof(float));
                        const bool use_hc_q8 = (w_up->type == GGML_TYPE_Q4_K && use_q4_dot4_enabled() && w_up->ne[0] == 256 && (ka.n_embd % 32u) == 0u);
                        const bool use_hc_pq = (w_up->type == GGML_TYPE_PQ4_1 && w_up->ne[0] == 256 && (ka.n_embd % 128u) == 0u);
                        uint64_t hc_q8_va = 0; kiln_gpu_buffer * hc_q8_bo = nullptr; uint32_t hc_q8_st = 0; int hc_q8_slot = -1;
                        uint64_t hc_q81_va = 0; kiln_gpu_buffer * hc_q81_bo = nullptr; uint32_t hc_q81_st = 0; int hc_q81_slot = -1;
                        if (use_hc_q8) {
                            if (alloc_q8_1_slot_locked(state, vad, ka.n_embd, static_cast<uint32_t>(nt), ka.dst_nb1,
                                                       hc_q8_va, hc_q8_bo, hc_q8_st, hc_q8_slot)) {
                                ka.q8_va  = hc_q8_va;
                                ka.q8_nb1 = hc_q8_st;
                            }
                        } else if (use_hc_pq) {
                            if (alloc_q8_pq_slot_locked(state, vad, ka.n_embd, static_cast<uint32_t>(nt), ka.dst_nb1,
                                                        hc_q8_va, hc_q8_bo, hc_q8_st, hc_q8_slot)) {
                                ka.q8_va  = hc_q8_va;
                                ka.q8_nb1 = hc_q8_st;
                            }
                            if (nt == 1 && alloc_q8_1_slot_locked(state, vad, ka.n_embd, 1u, ka.dst_nb1,
                                                                  hc_q81_va, hc_q81_bo, hc_q81_st, hc_q81_slot)) {
                                ka.q8_1_va  = hc_q81_va;
                                ka.q8_1_nb1 = hc_q81_st;
                            }
                        }
                        kiln_gpu_buffer * bufs[7] = { bowu, bolo, boxn, bow, bod, hc_q8_bo, hc_q81_bo };
                        const uint32_t hc_pq_nbufs = hc_q81_bo ? 7u : (hc_q8_bo ? 6u : 5u);
                        const int hc_q4_kidx = use_hc_q8
                            ? state->kernels.hc_up_gate_mean_q4_K_q8
                            : state->kernels.hc_up_gate_mean_q4_K;
                        int rc = (w_up->type == GGML_TYPE_PQ4_1)
                            ? (use_hc_pq
                                ? launch_async_locked(state, state->kernels.hc_up_gate_mean_pq4_1_q8_q8out,
                                                      512u, div_ceil_u32(ka.n_embd, 128u), static_cast<uint32_t>(nt),
                                                      &ka, bufs, hc_pq_nbufs, 4)
                                : launch_async_locked(state, state->kernels.hc_up_gate_mean_pq4_1_q8,
                                                      128u, div_ceil_u32(ka.n_embd, 16u), static_cast<uint32_t>(nt),
                                                      &ka, bufs, 5u, 4))
                            : (w_up->type == GGML_TYPE_Q4_K)
                            ? launch_async_locked(state, hc_q4_kidx,
                                                  use_hc_q8 ? 256u : 128u, div_ceil_u32(ka.n_embd, use_hc_q8 ? 32u : 8u), static_cast<uint32_t>(nt),
                                                  &ka, bufs, hc_q8_bo ? 6u : 5u, 4)
                            : ((nt == 3 || nt == 4)
                            ? launch_async_locked(state,
                                                  (nt == 3) ? state->kernels.hc_up_gate_mean_q8_0_m3
                                                            : state->kernels.hc_up_gate_mean_q8_0_m4,
                                                  128u, div_ceil_u32(ka.n_embd, 4u), 1u,
                                                  &ka, bufs, 5u, 4)
                            : launch_async_locked(state, state->kernels.hc_up_gate_mean_q8_0,
                                                  128u, div_ceil_u32(ka.n_embd, 8u), static_cast<uint32_t>(nt),
                                                  &ka, bufs, 5u, 4));
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_MUL_MAT] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_MUL_MAT]++;
                            state->prof_op_launches[GGML_OP_MUL_MAT] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_MUL_MAT] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                        if (hc_q8_slot >= 0) {
                            if (use_hc_pq) state->q8_pq_cache[hc_q8_slot].x_va = vad;
                            else           state->q8_1_cache[hc_q8_slot].x_va  = vad;
                            record_dirty_range_locked(state, kiln_va_range{ hc_q8_va, hc_q8_va + static_cast<uint64_t>(hc_q8_st) * static_cast<uint64_t>(nt) });
                        }
                        if (hc_q81_slot >= 0) {
                            state->q8_1_cache[hc_q81_slot].x_va = vad;
                            record_dirty_range_locked(state, kiln_va_range{ hc_q81_va, hc_q81_va + hc_q81_st });
                        }
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 4;
                        continue;
                    }
                }
            }

            // Pattern 7: SCALE + UNARY(SILU)
            if (node->op == GGML_OP_SCALE && i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU &&
                ggml_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY })) {
                const struct ggml_tensor * sc_n = node;
                const struct ggml_tensor * un_n = cgraph->nodes[i + 1];
                const struct ggml_tensor * x    = sc_n->src[0];
                if (un_n->src[0] == sc_n && x && x->type == GGML_TYPE_F32 && un_n->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(x) && ggml_is_contiguous(un_n) && ggml_are_same_shape(x, un_n)) {
                    uint64_t vax = 0, vad = 0;
                    kiln_gpu_buffer * box = nullptr, * bod = nullptr;
                    const uint32_t n = static_cast<uint32_t>(ggml_nelements(un_n));
                    if (n > 0 && resolve_tensor_va(x, vax, box) && resolve_tensor_va(un_n, vad, bod)) {
                        kiln_va_range dsts[1], srcs[1];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(un_n, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(x, srcs[ns])) ++ns;
                        bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_barrier ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_scale_t ka = {};
                        ka.src_va = vax;
                        ka.dst_va = vad;
                        ka.n      = n;
                        ka.scale  = ggml_get_op_params_f32(sc_n, 0);
                        ka.bias   = ggml_get_op_params_f32(sc_n, 1);
                        ka.pad    = 1u; // fuse SILU
                        kiln_gpu_buffer * bufs[2] = { box, bod };
                        int rc = launch_async_locked(state, state->kernels.scale_f32,
                                                     64u, div_ceil_u32(n, 64u), 1u, &ka, bufs, 2u, 1);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_SCALE] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_SCALE]++;
                            state->prof_op_launches[GGML_OP_SCALE] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_SCALE] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 1;
                        continue;
                    }
                }
            }

            // Pattern 8: GDN_GATE = ADD(alpha, dt) + UNARY(SOFTPLUS) + MUL(a)
            if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SOFTPLUS &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
                ggml_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL })) {
                const struct ggml_tensor * n0 = node;
                const struct ggml_tensor * n1 = cgraph->nodes[i + 1];
                const struct ggml_tensor * n2 = cgraph->nodes[i + 2];
                const struct ggml_tensor * alpha = n0->src[0];
                const struct ggml_tensor * dt    = n0->src[1];
                const struct ggml_tensor * a     = (n2->src[0] == n1) ? n2->src[1]
                                                 : (n2->src[1] == n1 ? n2->src[0] : nullptr);
                if (n1->src[0] == n0 && alpha && dt && a &&
                    alpha->type == GGML_TYPE_F32 && dt->type == GGML_TYPE_F32 &&
                    a->type == GGML_TYPE_F32 && n2->type == GGML_TYPE_F32 &&
                    alpha->nb[0] == 4 && dt->nb[0] == 4 && a->nb[0] == 4 && n2->nb[0] == 4 &&
                    ggml_are_same_shape(alpha, n2) && n2->ne[3] == 1 &&
                    dt->ne[0] == n2->ne[0] && dt->ne[1] == 1 && dt->ne[2] == 1 && dt->ne[3] == 1 &&
                    a->ne[0] == n2->ne[0] && a->ne[1] == 1 && a->ne[2] == 1 && a->ne[3] == 1 &&
                    fits_u32_size(alpha->nb[1]) && fits_u32_size(alpha->nb[2]) &&
                    fits_u32_size(n2->nb[1]) && fits_u32_size(n2->nb[2])) {
                    uint64_t vaa = 0, vadt = 0, va_a = 0, vad = 0;
                    kiln_gpu_buffer * boa = nullptr, * bodt = nullptr, * bo_a = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(alpha, vaa, boa) && resolve_tensor_va(dt, vadt, bodt) &&
                        resolve_tensor_va(a, va_a, bo_a) && resolve_tensor_va(n2, vad, bod)) {
                        kiln_va_range dsts[1], srcs[3];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(n2, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(alpha, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(dt, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(a, srcs[ns])) ++ns;
                        bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_barrier ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_gdn_gate_t ka = {};
                        ka.alpha_va = vaa;
                        ka.dt_va    = vadt;
                        ka.a_va     = va_a;
                        ka.dst_va   = vad;
                        ka.ne0      = static_cast<uint32_t>(n2->ne[0]);
                        ka.a_nb1    = static_cast<uint32_t>(alpha->nb[1]);
                        ka.a_nb2    = static_cast<uint32_t>(alpha->nb[2]);
                        ka.d_nb1    = static_cast<uint32_t>(n2->nb[1]);
                        ka.d_nb2    = static_cast<uint32_t>(n2->nb[2]);
                        kiln_gpu_buffer * bufs[4] = { boa, bodt, bo_a, bod };
                        int rc = launch_async_locked(state, state->kernels.gdn_gate_f32, 64u,
                                                     div_ceil_u32(ka.ne0, 64u),
                                                     static_cast<uint32_t>(n2->ne[1]),
                                                     &ka, bufs, 4u, 1,
                                                     static_cast<uint32_t>(n2->ne[2]));
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_UNARY] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_UNARY]++;
                            state->prof_op_launches[GGML_OP_UNARY] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_UNARY] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 2;
                        continue;
                    }
                }
            }

            // Pattern 9: KDA_CONV + VIEW... + CPY (write updated conv state directly into cache!)
            if (node->op == GGML_OP_KDA_CONV && i + 1 < cgraph->n_nodes &&
                ggml_get_op_params_i32(node, 0) == 0 /* n_snap == 0 */) {
                int k_cpy = -1;
                for (int k = i + 1; k < cgraph->n_nodes && k - i < 16; ++k) {
                    const enum ggml_op op_k = cgraph->nodes[k]->op;
                    if (op_k == GGML_OP_VIEW || op_k == GGML_OP_RESHAPE || op_k == GGML_OP_NONE) continue;
                    if (op_k == GGML_OP_CPY) k_cpy = k;
                    break;
                }
                if (k_cpy > i) {
                    const struct ggml_tensor * cand   = cgraph->nodes[k_cpy];
                    const struct ggml_tensor * src_st = cand->src[0];
                    const struct ggml_tensor * cd     = cand->src[1];
                    const struct ggml_tensor * st_in  = node->src[0];
                    const uint32_t d_inner   = static_cast<uint32_t>(node->src[4]->ne[1]);
                    const uint32_t n_tok     = static_cast<uint32_t>(node->src[1]->ne[1]);
                    const uint32_t n_streams = (ggml_get_op_params_i32(node, 1) == 1) ? 1u : 3u;
                    const size_t out_bytes   = static_cast<size_t>(n_streams) * d_inner * n_tok * sizeof(float);
                    const int64_t st_elems   = st_in->ne[0] * st_in->ne[1];
                    if (src_st && cd && cd->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(src_st) && ggml_is_contiguous(cd) &&
                        ggml_nelements(src_st) == st_elems && ggml_nelements(cd) == st_elems) {
                        const struct ggml_tensor * base = src_st;
                        size_t st_offs = 0;
                        for (int hop = 0; hop < 4 && base && base != node; ++hop) {
                            st_offs += base->view_offs;
                            base = base->view_src;
                        }
                        bool safe = (base == node && st_offs == out_bytes);
                        if (safe) {
                            for (int m = k_cpy + 1; m < cgraph->n_nodes && safe; ++m) {
                                const struct ggml_tensor * mn = cgraph->nodes[m];
                                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                    const struct ggml_tensor * ms = mn->src[s];
                                    if (!ms) continue;
                                    if (ms == src_st) { safe = false; break; }
                                    if (ms == node && !(mn->op == GGML_OP_VIEW && mn->view_offs < out_bytes)) {
                                        safe = false; break;
                                    }
                                    if (ms->view_src == node && ms->view_offs >= out_bytes) {
                                        safe = false; break;
                                    }
                                }
                            }
                        }
                        uint64_t vacd = 0;
                        kiln_gpu_buffer * bocd = nullptr;
                        if (safe && resolve_tensor_va(cd, vacd, bocd)) {
                            kiln_va_range dsts[2], srcs[GGML_MAX_SRC];
                            int nd = 0, ns = 0;
                            if (resolve_tensor_va_range(node, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(cd, dsts[nd])) ++nd;
                            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                if (node->src[s] && resolve_tensor_va_range(node->src[s], srcs[ns])) ++ns;
                            }
                            bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                            state->cur_barrier = need_barrier ? 1 : 0;
                            state->cur_issued_barrier = false;
                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                            std::chrono::steady_clock::time_point t0;
                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                            const uint32_t cd_stride = static_cast<uint32_t>(st_in->ne[0]);
                            enum ggml_status st = launch_kda_conv_locked(state, node, vacd, bocd, cd_stride);
                            if (st != GGML_STATUS_SUCCESS) { ensure_idle_locked(state); return st; }
                            if (profile_ops) {
                                (void) kiln_gpu_flush(state->gpu);
                                ensure_idle_locked(state);
                                state->prof_op_ns[GGML_OP_KDA_CONV] += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                            }
                            if (collect_stats || profile_ops) {
                                state->prof_op_nodes[GGML_OP_KDA_CONV]++;
                                state->prof_op_launches[GGML_OP_KDA_CONV] += (state->prof_launches - lb);
                                state->prof_op_barriers[GGML_OP_KDA_CONV] += (state->prof_barriers - bb);
                            }
                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                            for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                            for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                            i = k_cpy;
                            continue;
                        }
                    }
                }
            }

            // Pattern 10: TOPK_MOE (early softmax + argsort + view + get_rows [+ norm] [+ scale])
            if (node->op == GGML_OP_SOFT_MAX && i + 4 < cgraph->n_nodes &&
                node->src[1] == nullptr && ggml_get_op_params_f32(node, 0) == 1.0f &&
                ggml_get_op_params_f32(node, 1) == 0.0f) {
                bool matched_norm = false;
                bool matched_raw  = false;
                if (i + 9 < cgraph->n_nodes &&
                    ggml_can_fuse_subgraph(cgraph, i,
                        { GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
                          GGML_OP_RESHAPE,  GGML_OP_SUM_ROWS, GGML_OP_CLAMP,  GGML_OP_DIV,  GGML_OP_RESHAPE },
                        { i + 3, i + 9 })) {
                    matched_norm = true;
                } else if (ggml_can_fuse_subgraph(cgraph, i,
                        { GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS },
                        { i + 3, i + 4 })) {
                    matched_raw = true;
                }
                if (matched_norm || matched_raw) {
                    int end_idx = matched_norm ? (i + 9) : (i + 4);
                    const struct ggml_tensor * sm_n   = node;
                    const struct ggml_tensor * as_n   = cgraph->nodes[i + 2];
                    const struct ggml_tensor * ids_n  = cgraph->nodes[i + 3];
                    const struct ggml_tensor * gr_n   = cgraph->nodes[i + 4];
                    const struct ggml_tensor * w_out  = cgraph->nodes[end_idx];
                    const struct ggml_tensor * logits = sm_n->src[0];
                    bool has_scale = false;
                    float w_scale  = 1.0f;
                    if (end_idx + 1 < cgraph->n_nodes && cgraph->nodes[end_idx + 1]->op == GGML_OP_SCALE &&
                        cgraph->nodes[end_idx + 1]->src[0] == w_out &&
                        ggml_get_op_params_f32(cgraph->nodes[end_idx + 1], 1) == 0.0f &&
                        ggml_can_fuse_subgraph(cgraph, end_idx, { w_out->op, GGML_OP_SCALE }, { end_idx + 1 })) {
                        has_scale = true;
                        w_scale   = ggml_get_op_params_f32(cgraph->nodes[end_idx + 1], 0);
                        end_idx  += 1;
                        w_out     = cgraph->nodes[end_idx];
                    }
                    const int64_t n_exp = logits ? logits->ne[0] : 0;
                    const int64_t n_tok = logits ? logits->ne[1] : 0;
                    const int64_t top_k = ids_n ? ids_n->ne[0] : 0;
                    if (logits && logits->type == GGML_TYPE_F32 && ggml_is_contiguous(logits) &&
                        logits->ne[2] == 1 && logits->ne[3] == 1 &&
                        n_exp >= 1 && n_exp <= 256 && top_k >= 1 && top_k <= 16 && n_tok >= 1 &&
                        as_n->src[0] == sm_n && ggml_get_op_params_i32(as_n, 0) == GGML_SORT_ORDER_DESC &&
                        ids_n->view_src == as_n && ids_n->view_offs == 0 && ids_n->type == GGML_TYPE_I32 &&
                        ids_n->ne[1] == n_tok && ids_n->ne[2] == 1 && ids_n->ne[3] == 1 &&
                        gr_n->src[1] == ids_n && w_out->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(w_out) && ggml_nelements(w_out) == top_k * n_tok &&
                        fits_u32_size(ids_n->nb[1])) {
                        uint64_t val = 0, vai = 0, vaw = 0;
                        kiln_gpu_buffer * bol = nullptr, * boi = nullptr, * bow = nullptr;
                        if (resolve_tensor_va(logits, val, bol) && resolve_tensor_va(ids_n, vai, boi) &&
                            resolve_tensor_va(w_out, vaw, bow)) {
                            kiln_va_range dsts[2], srcs[1];
                            int nd = 0, ns = 0;
                            if (resolve_tensor_va_range(ids_n, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(w_out, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(logits, srcs[ns])) ++ns;
                            bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                            state->cur_barrier = need_barrier ? 1 : 0;
                            state->cur_issued_barrier = false;
                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                            std::chrono::steady_clock::time_point t0;
                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                            ggml_kiln::ka_topk_moe_t ka = {};
                            ka.logits_va  = val;
                            ka.ids_va     = vai;
                            ka.weights_va = vaw;
                            ka.n_experts  = static_cast<uint32_t>(n_exp);
                            ka.top_k      = static_cast<uint32_t>(top_k);
                            ka.flags      = (matched_norm ? 1u : 0u) | (has_scale ? 4u : 0u);
                            ka.clamp_min  = matched_norm ? ggml_get_op_params_f32(cgraph->nodes[i + 7], 0) : 0.0f;
                            ka.clamp_max  = matched_norm ? ggml_get_op_params_f32(cgraph->nodes[i + 7], 1) : 1.0f;
                            ka.scale      = w_scale;
                            ka.ids_nb1    = static_cast<uint32_t>(ids_n->nb[1]);
                            kiln_gpu_buffer * bufs[3] = { bol, boi, bow };
                            int rc = launch_async_locked(state, state->kernels.topk_moe_f32, 32u,
                                                         static_cast<uint32_t>(n_tok), 1u, &ka, bufs, 3u, 1);
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                            if (profile_ops) {
                                (void) kiln_gpu_flush(state->gpu);
                                ensure_idle_locked(state);
                                state->prof_op_ns[GGML_OP_ARGSORT] += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                            }
                            if (collect_stats || profile_ops) {
                                state->prof_op_nodes[GGML_OP_ARGSORT]++;
                                state->prof_op_launches[GGML_OP_ARGSORT] += (state->prof_launches - lb);
                                state->prof_op_barriers[GGML_OP_ARGSORT] += (state->prof_barriers - bb);
                            }
                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                            for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                            for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                            i = end_idx;
                            continue;
                        }
                    }
                }
            }

            // Pattern 11A: HC_COMBINE + [RESHAPE(w_norm)] + RMS_NORM + MUL -> 1 kernel (n_embd == 2048)!
            // Writes BOTH r_dst and xn_dst in one pass, eliminating 79 rms_norm_fused_f32 launches + barriers/tok.
            if (node->op == GGML_OP_REPEAT && i + 8 < cgraph->n_nodes &&
                cgraph->nodes[i + 6]->op == GGML_OP_ADD) {
                int k_rms = -1, k_mul = -1;
                if (i + 9 < cgraph->n_nodes &&
                    cgraph->nodes[i + 7]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[i + 8]->op == GGML_OP_RMS_NORM &&
                    cgraph->nodes[i + 9]->op == GGML_OP_MUL) {
                    k_rms = i + 8;
                    k_mul = i + 9;
                } else if (cgraph->nodes[i + 7]->op == GGML_OP_RMS_NORM &&
                           cgraph->nodes[i + 8]->op == GGML_OP_MUL) {
                    k_rms = i + 7;
                    k_mul = i + 8;
                }
                if (k_rms >= 0) {
                    const int idxs9[9] = { i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, k_rms, k_mul };
                    const ggml_op ops9[9] = {
                        GGML_OP_REPEAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE,
                        GGML_OP_RESHAPE, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL
                    };
                    const int outs2[2] = { i + 6, k_mul };
                    if (ggml_can_fuse_subgraph_ext(cgraph, idxs9, 9, ops9, outs2, 2)) {
                        const struct ggml_tensor * n0 = cgraph->nodes[i + 0];
                        const struct ggml_tensor * n1 = cgraph->nodes[i + 1];
                        const struct ggml_tensor * n2 = cgraph->nodes[i + 2];
                        const struct ggml_tensor * n3 = cgraph->nodes[i + 3];
                        const struct ggml_tensor * n4 = cgraph->nodes[i + 4];
                        const struct ggml_tensor * n5 = cgraph->nodes[i + 5];
                        const struct ggml_tensor * n6 = cgraph->nodes[i + 6];
                        const struct ggml_tensor * n_rms = cgraph->nodes[k_rms];
                        const struct ggml_tensor * n_mul = cgraph->nodes[k_mul];
                        const struct ggml_tensor * w_norm = (n_mul->src[0] == n_rms) ? n_mul->src[1]
                                                          : (n_mul->src[1] == n_rms ? n_mul->src[0] : nullptr);
                        if (ggml_get_unary_op(n2) == GGML_UNARY_OP_SIGMOID &&
                            ggml_get_op_params_f32(n1, 1) == 0.0f && ggml_get_op_params_f32(n3, 1) == 0.0f &&
                            n2->src[0] == n1 && n3->src[0] == n2 && n4->src[0] == n3 &&
                            ((n5->src[0] == n0 && n5->src[1] == n4) || (n5->src[0] == n4 && n5->src[1] == n0)) &&
                            n_rms->src[0] == n6 && w_norm) {
                            const struct ggml_tensor * r   = (n6->src[0] == n5) ? n6->src[1] : (n6->src[1] == n5 ? n6->src[0] : nullptr);
                            const struct ggml_tensor * y   = n0->src[0];
                            const struct ggml_tensor * inj = n1->src[0];
                            const int64_t n_embd = n6->ne[0], hc = n6->ne[1], nt = n6->ne[2];
                            const bool w_ok = (w_norm->type == GGML_TYPE_F32 && ggml_is_contiguous(w_norm) &&
                                               w_norm->ne[0] == 2048 && (w_norm->ne[1] == hc || w_norm->ne[1] == 1) &&
                                               w_norm->ne[2] == 1 && w_norm->ne[3] == 1);
                            if (r && y && inj && w_ok && n_embd == 2048 && hc > 0 && nt > 0 &&
                                r->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 &&
                                inj->type == GGML_TYPE_F32 && n6->type == GGML_TYPE_F32 && n_mul->type == GGML_TYPE_F32 &&
                                ggml_is_contiguous(r) && ggml_is_contiguous(y) &&
                                ggml_is_contiguous(inj) && ggml_is_contiguous(n6) && ggml_is_contiguous(n_mul) &&
                                n6->ne[3] == 1 && ggml_are_same_shape(r, n6) && ggml_are_same_shape(n0, n6) &&
                                ggml_are_same_shape(n5, n6) && ggml_are_same_shape(n_mul, n6) &&
                                y->ne[0] == n_embd && y->ne[1] == 1 && y->ne[2] == nt && y->ne[3] == 1 &&
                                inj->ne[0] == hc && inj->ne[1] == nt && inj->ne[2] == 1 && inj->ne[3] == 1 &&
                                n4->ne[0] == 1 && n4->ne[1] == hc && n4->ne[2] == nt && n4->ne[3] == 1 &&
                                n6->data != y->data && n6->data != w_norm->data &&
                                n_mul->data != n6->data && n_mul->data != w_norm->data) {
                                uint64_t var = 0, vay = 0, vai = 0, vaw = 0, vard = 0, vaxd = 0;
                                kiln_gpu_buffer * bor = nullptr, * boy = nullptr, * boi = nullptr, * bow = nullptr, * bord = nullptr, * boxd = nullptr;
                                if (resolve_tensor_va(r, var, bor) && resolve_tensor_va(y, vay, boy) &&
                                    resolve_tensor_va(inj, vai, boi) && resolve_tensor_va(w_norm, vaw, bow) &&
                                    resolve_tensor_va(n6, vard, bord) && resolve_tensor_va(n_mul, vaxd, boxd)) {
                                    kiln_va_range dsts[2], srcs[4];
                                    int nd = 0, ns = 0;
                                    if (resolve_tensor_va_range(n6, dsts[nd])) ++nd;
                                    if (resolve_tensor_va_range(n_mul, dsts[nd])) ++nd;
                                    if (resolve_tensor_va_range(r, srcs[ns])) ++ns;
                                    if (resolve_tensor_va_range(y, srcs[ns])) ++ns;
                                    if (resolve_tensor_va_range(inj, srcs[ns])) ++ns;
                                    if (resolve_tensor_va_range(w_norm, srcs[ns])) ++ns;
                                    bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                                    state->cur_barrier = need_barrier ? 1 : 0;
                                    state->cur_issued_barrier = false;
                                    const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                                    std::chrono::steady_clock::time_point t0;
                                    if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                                    ggml_kiln::ka_hc_combine_rms_norm_t ka = {};
                                    ka.r_va      = var;
                                    ka.y_va      = vay;
                                    ka.inj_va    = vai;
                                    ka.w_norm_va = vaw;
                                    ka.r_dst_va  = vard;
                                    ka.xn_dst_va = vaxd;
                                    ka.hc        = static_cast<uint32_t>(hc);
                                    ka.s1        = ggml_get_op_params_f32(n1, 0);
                                    ka.s2        = ggml_get_op_params_f32(n3, 0);
                                    ka.eps       = ggml_get_op_params_f32(n_rms, 0);
                                    ka.w_nb1     = (w_norm->ne[1] > 1) ? static_cast<uint32_t>(w_norm->nb[1]) : 0u;
                                    const bool alias_y = (n_mul->data == y->data);
                                    uint64_t hc_q8_va = 0; kiln_gpu_buffer * hc_q8_bo = nullptr; uint32_t hc_q8_st = 0; int hc_q8_slot = -1;
                                    const bool hc_q8_pq = state->prefer_q8_pq;
                                    if (!alias_y && use_q4_dot4_enabled() && nt == 1) {
                                        const uint32_t flat_k = 2048u * static_cast<uint32_t>(hc);
                                        const bool ok_q = hc_q8_pq
                                            ? alloc_q8_pq_slot_locked(state, vaxd, flat_k, 1u, flat_k * 4u, hc_q8_va, hc_q8_bo, hc_q8_st, hc_q8_slot)
                                            : alloc_q8_1_slot_locked(state, vaxd, flat_k, 1u, flat_k * 4u, hc_q8_va, hc_q8_bo, hc_q8_st, hc_q8_slot);
                                        if (ok_q) {
                                            const uint64_t enc_va = hc_q8_pq ? (hc_q8_va | 1ULL) : hc_q8_va;
                                            ka.q8_va_lo = static_cast<uint32_t>(enc_va & 0xffffffffULL);
                                            ka.q8_va_hi = static_cast<uint32_t>(enc_va >> 32);
                                        }
                                    }
                                    kiln_gpu_buffer * bufs[7] = { bor, boy, boi, bow, bord, boxd, hc_q8_bo };
                                    int rc = alias_y
                                        ? launch_async_locked(state, state->kernels.hc_combine_rms_norm_1wg_f32,
                                                              512u, 1u, static_cast<uint32_t>(nt),
                                                              &ka, bufs, 6u, 4)
                                        : launch_async_locked(state, state->kernels.hc_combine_rms_norm_f32,
                                                              256u, ka.hc, static_cast<uint32_t>(nt),
                                                              &ka, bufs, hc_q8_bo ? 7u : 6u, 4);
                                    if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                    if (profile_ops) {
                                        (void) kiln_gpu_flush(state->gpu);
                                        ensure_idle_locked(state);
                                        state->prof_op_ns[GGML_OP_RMS_NORM] += static_cast<uint64_t>(
                                            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                                    }
                                    if (collect_stats || profile_ops) {
                                        state->prof_op_nodes[GGML_OP_RMS_NORM]++;
                                        state->prof_op_launches[GGML_OP_RMS_NORM] += (state->prof_launches - lb);
                                        state->prof_op_barriers[GGML_OP_RMS_NORM] += (state->prof_barriers - bb);
                                    }
                                    if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                                    for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                                    if (hc_q8_slot >= 0) {
                                        if (hc_q8_pq) state->q8_pq_cache[hc_q8_slot].x_va = vaxd;
                                        else          state->q8_1_cache[hc_q8_slot].x_va  = vaxd;
                                        record_dirty_range_locked(state, kiln_va_range{ hc_q8_va, hc_q8_va + hc_q8_st });
                                    }
                                    for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                                    if (sync_op && state->pending_async) ensure_idle_locked(state);
                                    i = k_mul;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // Pattern 11: HC_COMBINE = REPEAT + SCALE + SIGMOID + SCALE + RESHAPE + MUL + ADD (7 nodes -> 1 kernel!)
            if (node->op == GGML_OP_REPEAT && i + 6 < cgraph->n_nodes &&
                ggml_can_fuse_subgraph(cgraph, i,
                    { GGML_OP_REPEAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_RESHAPE, GGML_OP_MUL, GGML_OP_ADD },
                    { i + 6 })) {
                const struct ggml_tensor * n0 = cgraph->nodes[i + 0];
                const struct ggml_tensor * n1 = cgraph->nodes[i + 1];
                const struct ggml_tensor * n2 = cgraph->nodes[i + 2];
                const struct ggml_tensor * n3 = cgraph->nodes[i + 3];
                const struct ggml_tensor * n4 = cgraph->nodes[i + 4];
                const struct ggml_tensor * n5 = cgraph->nodes[i + 5];
                const struct ggml_tensor * n6 = cgraph->nodes[i + 6];
                if (ggml_get_unary_op(n2) == GGML_UNARY_OP_SIGMOID &&
                    ggml_get_op_params_f32(n1, 1) == 0.0f && ggml_get_op_params_f32(n3, 1) == 0.0f &&
                    n2->src[0] == n1 && n3->src[0] == n2 && n4->src[0] == n3 &&
                    ((n5->src[0] == n0 && n5->src[1] == n4) || (n5->src[0] == n4 && n5->src[1] == n0))) {
                    const struct ggml_tensor * r   = (n6->src[0] == n5) ? n6->src[1] : (n6->src[1] == n5 ? n6->src[0] : nullptr);
                    const struct ggml_tensor * y   = n0->src[0];
                    const struct ggml_tensor * inj = n1->src[0];
                    const int64_t n_embd = n6->ne[0], hc = n6->ne[1], nt = n6->ne[2];
                    if (r && y && inj &&
                        r->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 &&
                        inj->type == GGML_TYPE_F32 && n6->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(r) && ggml_is_contiguous(y) &&
                        ggml_is_contiguous(inj) && ggml_is_contiguous(n6) &&
                        n6->ne[3] == 1 && n_embd > 0 && hc > 0 && nt > 0 &&
                        ggml_are_same_shape(r, n6) && ggml_are_same_shape(n0, n6) && ggml_are_same_shape(n5, n6) &&
                        y->ne[0] == n_embd && y->ne[1] == 1 && y->ne[2] == nt && y->ne[3] == 1 &&
                        inj->ne[0] == hc && inj->ne[1] == nt && inj->ne[2] == 1 && inj->ne[3] == 1 &&
                        n4->ne[0] == 1 && n4->ne[1] == hc && n4->ne[2] == nt && n4->ne[3] == 1) {
                        uint64_t var = 0, vay = 0, vai = 0, vad = 0;
                        kiln_gpu_buffer * bor = nullptr, * boy = nullptr, * boi = nullptr, * bod = nullptr;
                        if (resolve_tensor_va(r, var, bor) && resolve_tensor_va(y, vay, boy) &&
                            resolve_tensor_va(inj, vai, boi) && resolve_tensor_va(n6, vad, bod)) {
                            kiln_va_range dsts[1], srcs[3];
                            int nd = 0, ns = 0;
                            if (resolve_tensor_va_range(n6, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(r, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(y, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(inj, srcs[ns])) ++ns;
                            bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                            state->cur_barrier = need_barrier ? 1 : 0;
                            state->cur_issued_barrier = false;
                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                            std::chrono::steady_clock::time_point t0;
                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                            ggml_kiln::ka_hc_combine_t ka = {};
                            ka.r_va   = var;
                            ka.y_va   = vay;
                            ka.inj_va = vai;
                            ka.dst_va = vad;
                            ka.n_embd = static_cast<uint32_t>(n_embd);
                            ka.hc     = static_cast<uint32_t>(hc);
                            ka.s1     = ggml_get_op_params_f32(n1, 0);
                            ka.s2     = ggml_get_op_params_f32(n3, 0);
                            kiln_gpu_buffer * bufs[4] = { bor, boy, boi, bod };
                            int rc = launch_async_locked(state, state->kernels.hc_combine_f32, 64u,
                                                         div_ceil_u32(ka.n_embd, 256u), static_cast<uint32_t>(nt),
                                                         &ka, bufs, 4u, 1);
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                            if (profile_ops) {
                                (void) kiln_gpu_flush(state->gpu);
                                ensure_idle_locked(state);
                                state->prof_op_ns[GGML_OP_ADD] += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                            }
                            if (collect_stats || profile_ops) {
                                state->prof_op_nodes[GGML_OP_ADD]++;
                                state->prof_op_launches[GGML_OP_ADD] += (state->prof_launches - lb);
                                state->prof_op_barriers[GGML_OP_ADD] += (state->prof_barriers - bb);
                            }
                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                            for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                            for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                            i += 6;
                            continue;
                        }
                    }
                }
            }

            // Pattern 12: HC_GATE_MEAN = SIGMOID(gl) + MUL(xn, .) + RESHAPE + DSV4_MOE_WSUM (4 nodes -> 1 kernel!)
            if (node->op == GGML_OP_UNARY && i + 3 < cgraph->n_nodes &&
                ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
                ggml_can_fuse_subgraph(cgraph, i,
                    { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_DSV4_MOE_WSUM },
                    { i + 3 })) {
                const struct ggml_tensor * n0 = cgraph->nodes[i + 0];
                const struct ggml_tensor * n1 = cgraph->nodes[i + 1];
                const struct ggml_tensor * n2 = cgraph->nodes[i + 2];
                const struct ggml_tensor * n3 = cgraph->nodes[i + 3];
                const struct ggml_tensor * gl = n0->src[0];
                const struct ggml_tensor * xn = (n1->src[0] == n0) ? n1->src[1] : (n1->src[1] == n0 ? n1->src[0] : nullptr);
                const struct ggml_tensor * w  = n3->src[1];
                const int64_t n_embd = n2->ne[0], hc = n2->ne[1], nt = n2->ne[2];
                if (n2->src[0] == n1 && n3->src[0] == n2 && gl && xn && w &&
                    gl->type == GGML_TYPE_F32 && xn->type == GGML_TYPE_F32 &&
                    w->type == GGML_TYPE_F32 && n3->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(gl) && ggml_is_contiguous(xn) &&
                    ggml_is_contiguous(w) && ggml_is_contiguous(n3) &&
                    ggml_are_same_shape(gl, xn) && n2->ne[3] == 1 && n_embd > 0 && hc > 0 && nt > 0 &&
                    ggml_nelements(gl) == n_embd * hc * nt && ggml_nelements(w) == hc * nt &&
                    n3->ne[0] == n_embd && n3->ne[1] == nt && n3->ne[2] == 1 && n3->ne[3] == 1 &&
                    n3->data != xn->data && n3->data != gl->data && n3->data != w->data) {
                    uint64_t vax = 0, vag = 0, vaw = 0, vad = 0;
                    kiln_gpu_buffer * box = nullptr, * bog = nullptr, * bow = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(xn, vax, box) && resolve_tensor_va(gl, vag, bog) &&
                        resolve_tensor_va(w, vaw, bow) && resolve_tensor_va(n3, vad, bod)) {
                        kiln_va_range dsts[1], srcs[3];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(n3, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(xn, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(gl, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(w, srcs[ns])) ++ns;
                        bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_barrier ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_hc_gate_mean_t ka = {};
                        ka.xn_va  = vax;
                        ka.gl_va  = vag;
                        ka.w_va   = vaw;
                        ka.dst_va = vad;
                        ka.n_embd = static_cast<uint32_t>(n_embd);
                        ka.hc     = static_cast<uint32_t>(hc);
                        kiln_gpu_buffer * bufs[4] = { box, bog, bow, bod };
                        int rc = launch_async_locked(state, state->kernels.hc_gate_mean_f32, 64u,
                                                     div_ceil_u32(ka.n_embd, 256u), static_cast<uint32_t>(nt),
                                                     &ka, bufs, 4u, 1);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_DSV4_MOE_WSUM] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_DSV4_MOE_WSUM]++;
                            state->prof_op_launches[GGML_OP_DSV4_MOE_WSUM] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_DSV4_MOE_WSUM] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 3;
                        continue;
                    }
                }
            }

            // Pattern 13C: DSV4_MOE_WSUM + SIGMOID + MUL + ADD + RESHAPE(y3d) + [RESHAPE(w_norm)] +
            //              HC_COMBINE(7 ops) + [RESHAPE(w_norm)] + RMS_NORM + MUL -> 1 kernel (n_embd == 2048)!
            // Fuses 14 ops into 1 single-WG kernel, eliminating 39 launches + 39 full GPU barriers/tok.
            if (node->op == GGML_OP_DSV4_MOE_WSUM && i + 13 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 3]->op == GGML_OP_ADD &&
                cgraph->nodes[i + 4]->op == GGML_OP_RESHAPE) {
                int k_rep = -1;
                if (cgraph->nodes[i + 5]->op == GGML_OP_REPEAT) {
                    k_rep = i + 5;
                } else if (i + 14 < cgraph->n_nodes &&
                           cgraph->nodes[i + 5]->op == GGML_OP_RESHAPE &&
                           cgraph->nodes[i + 6]->op == GGML_OP_REPEAT) {
                    k_rep = i + 6;
                }
                int k_rms = -1, k_mul = -1;
                if (k_rep >= 0 && k_rep + 8 < cgraph->n_nodes &&
                    cgraph->nodes[k_rep + 6]->op == GGML_OP_ADD) {
                    if (cgraph->nodes[k_rep + 7]->op == GGML_OP_RMS_NORM &&
                        cgraph->nodes[k_rep + 8]->op == GGML_OP_MUL) {
                        k_rms = k_rep + 7;
                        k_mul = k_rep + 8;
                    } else if (k_rep + 9 < cgraph->n_nodes &&
                               cgraph->nodes[k_rep + 7]->op == GGML_OP_RESHAPE &&
                               cgraph->nodes[k_rep + 8]->op == GGML_OP_RMS_NORM &&
                               cgraph->nodes[k_rep + 9]->op == GGML_OP_MUL) {
                        k_rms = k_rep + 8;
                        k_mul = k_rep + 9;
                    }
                }
                if (k_rms >= 0) {
                    const int idxs14[14] = {
                        i, i + 1, i + 2, i + 3, i + 4,
                        k_rep, k_rep + 1, k_rep + 2, k_rep + 3, k_rep + 4, k_rep + 5, k_rep + 6,
                        k_rms, k_mul
                    };
                    const ggml_op ops14[14] = {
                        GGML_OP_DSV4_MOE_WSUM, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RESHAPE,
                        GGML_OP_REPEAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE,
                        GGML_OP_RESHAPE, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL
                    };
                    const int outs2[2] = { k_rep + 6, k_mul };
                    if (ggml_can_fuse_subgraph_ext(cgraph, idxs14, 14, ops14, outs2, 2)) {
                        const struct ggml_tensor * wsum_n = node;
                        const struct ggml_tensor * sig_n  = cgraph->nodes[i + 1];
                        const struct ggml_tensor * mul_s  = cgraph->nodes[i + 2];
                        const struct ggml_tensor * add_n  = cgraph->nodes[i + 3];
                        const struct ggml_tensor * y3d_n  = cgraph->nodes[i + 4];
                        const struct ggml_tensor * n0     = cgraph->nodes[k_rep + 0];
                        const struct ggml_tensor * n1     = cgraph->nodes[k_rep + 1];
                        const struct ggml_tensor * n2     = cgraph->nodes[k_rep + 2];
                        const struct ggml_tensor * n3     = cgraph->nodes[k_rep + 3];
                        const struct ggml_tensor * n4     = cgraph->nodes[k_rep + 4];
                        const struct ggml_tensor * n5     = cgraph->nodes[k_rep + 5];
                        const struct ggml_tensor * n6     = cgraph->nodes[k_rep + 6];
                        const struct ggml_tensor * n_rms  = cgraph->nodes[k_rms];
                        const struct ggml_tensor * n_mul  = cgraph->nodes[k_mul];
                        const struct ggml_tensor * mx     = wsum_n->src[0];
                        const struct ggml_tensor * mw     = wsum_n->src[1];
                        const struct ggml_tensor * b      = sig_n->src[0];
                        const struct ggml_tensor * a      = (mul_s->src[0] == sig_n) ? mul_s->src[1]
                                                          : (mul_s->src[1] == sig_n ? mul_s->src[0] : nullptr);
                        const struct ggml_tensor * r      = (n6->src[0] == n5) ? n6->src[1] : (n6->src[1] == n5 ? n6->src[0] : nullptr);
                        const struct ggml_tensor * inj    = n1->src[0];
                        const struct ggml_tensor * w_norm = (n_mul->src[0] == n_rms) ? n_mul->src[1]
                                                          : (n_mul->src[1] == n_rms ? n_mul->src[0] : nullptr);
                        const bool add_ok = (add_n->src[0] == wsum_n && add_n->src[1] == mul_s) ||
                                            (add_n->src[0] == mul_s  && add_n->src[1] == wsum_n);
                        if (add_ok && mx && mw && a && b && r && inj && w_norm &&
                            y3d_n->src[0] == add_n && n0->src[0] == y3d_n &&
                            ggml_get_unary_op(n2) == GGML_UNARY_OP_SIGMOID &&
                            ggml_get_op_params_f32(n1, 1) == 0.0f && ggml_get_op_params_f32(n3, 1) == 0.0f &&
                            n2->src[0] == n1 && n3->src[0] == n2 && n4->src[0] == n3 &&
                            ((n5->src[0] == n0 && n5->src[1] == n4) || (n5->src[0] == n4 && n5->src[1] == n0)) &&
                            n_rms->src[0] == n6) {
                            const int64_t n_embd = n6->ne[0], hc = n6->ne[1], nt = n6->ne[2];
                            const bool w_ok = (w_norm->type == GGML_TYPE_F32 && ggml_is_contiguous(w_norm) &&
                                               w_norm->ne[0] == 2048 && (w_norm->ne[1] == hc || w_norm->ne[1] == 1) &&
                                               w_norm->ne[2] == 1 && w_norm->ne[3] == 1);
                            if (w_ok && n_embd == 2048 && hc > 0 && nt > 0 &&
                                mx->type == GGML_TYPE_F32 && mw->type == GGML_TYPE_F32 &&
                                a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                                r->type == GGML_TYPE_F32 && inj->type == GGML_TYPE_F32 &&
                                n6->type == GGML_TYPE_F32 && n_mul->type == GGML_TYPE_F32 &&
                                ggml_is_contiguous(mx) && ggml_is_contiguous(mw) &&
                                ggml_is_contiguous(r) && ggml_is_contiguous(inj) &&
                                ggml_is_contiguous(n6) && ggml_is_contiguous(n_mul) &&
                                add_n->ne[0] == 2048 && add_n->ne[1] == nt && add_n->ne[2] == 1 && add_n->ne[3] == 1 &&
                                mx->ne[0] == 2048 && mx->ne[2] == nt && ggml_are_same_shape(a, add_n) &&
                                a->nb[0] == sizeof(float) && b->ne[2] == 1 && b->ne[3] == 1 &&
                                (b->ne[0] == 1 || (b->ne[0] == 2048 && b->nb[0] == sizeof(float))) &&
                                (b->ne[1] == 1 || b->ne[1] == nt) &&
                                n6->ne[3] == 1 && ggml_are_same_shape(r, n6) && ggml_are_same_shape(n0, n6) &&
                                ggml_are_same_shape(n5, n6) && ggml_are_same_shape(n_mul, n6) &&
                                y3d_n->ne[0] == 2048 && y3d_n->ne[1] == 1 && y3d_n->ne[2] == nt && y3d_n->ne[3] == 1 &&
                                inj->ne[0] == hc && inj->ne[1] == nt && inj->ne[2] == 1 && inj->ne[3] == 1 &&
                                n4->ne[0] == 1 && n4->ne[1] == hc && n4->ne[2] == nt && n4->ne[3] == 1 &&
                                n6->data != w_norm->data && n_mul->data != w_norm->data &&
                                n6->data != inj->data && n_mul->data != inj->data &&
                                n_mul->data != n6->data &&
                                fits_u32_size(mx->nb[1]) && fits_u32_size(mx->nb[2]) &&
                                fits_u32_size(mw->nb[1]) && fits_u32_size(a->nb[1]) &&
                                fits_u32_size(b->nb[1])) {
                                uint64_t vamx=0, vamw=0, vaa=0, vab=0, var=0, vai=0, vaw=0, vard=0, vaxd=0;
                                kiln_gpu_buffer *bomx=nullptr,*bomw=nullptr,*boa=nullptr,*bob=nullptr,*bor=nullptr,*boi=nullptr,*bow=nullptr,*bord=nullptr,*boxd=nullptr;
                                if (resolve_tensor_va(mx, vamx, bomx) && resolve_tensor_va(mw, vamw, bomw) &&
                                    resolve_tensor_va(a, vaa, boa) && resolve_tensor_va(b, vab, bob) &&
                                    resolve_tensor_va(r, var, bor) && resolve_tensor_va(inj, vai, boi) &&
                                    resolve_tensor_va(w_norm, vaw, bow) && resolve_tensor_va(n6, vard, bord) &&
                                    resolve_tensor_va(n_mul, vaxd, boxd)) {
                                    kiln_va_range dsts[2], srcs[7];
                                    int nd = 0, ns = 0;
                                    if (resolve_tensor_va_range(n6, dsts[nd])) ++nd;
                                    if (resolve_tensor_va_range(n_mul, dsts[nd])) ++nd;
                                    if (resolve_tensor_va_range(mx, srcs[ns])) ++ns;
                                    if (resolve_tensor_va_range(mw, srcs[ns])) ++ns;
                                    if (resolve_tensor_va_range(a, srcs[ns])) ++ns;
                                    if (resolve_tensor_va_range(b, srcs[ns])) ++ns;
                                    if (resolve_tensor_va_range(r, srcs[ns])) ++ns;
                                    if (resolve_tensor_va_range(inj, srcs[ns])) ++ns;
                                    if (resolve_tensor_va_range(w_norm, srcs[ns])) ++ns;
                                    bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                                    state->cur_barrier = need_barrier ? 1 : 0;
                                    state->cur_issued_barrier = false;
                                    const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                                    std::chrono::steady_clock::time_point t0;
                                    if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                                    ggml_kiln::ka_moe_wsum_shexp_hc_rms_t ka = {};
                                    ka.mx_va      = vamx;
                                    ka.mw_va      = vamw;
                                    ka.a_va       = vaa;
                                    ka.b_va       = vab;
                                    ka.r_va       = var;
                                    ka.inj_va     = vai;
                                    ka.w_norm_va  = vaw;
                                    ka.r_dst_va   = vard;
                                    ka.xn_dst_va  = vaxd;
                                    ka.n_used     = static_cast<uint32_t>(mx->ne[1]);
                                    ka.x_nb1      = static_cast<uint32_t>(mx->nb[1]);
                                    ka.x_nb2      = static_cast<uint32_t>(mx->nb[2]);
                                    ka.w_nb1      = static_cast<uint32_t>(mx->ne[1] * sizeof(float));
                                    ka.a_nb1      = static_cast<uint32_t>(a->nb[1]);
                                    ka.b_nb0      = (b->ne[0] == 1) ? 0u : static_cast<uint32_t>(b->nb[0]);
                                    ka.b_nb1      = (b->ne[1] == 1) ? 0u : static_cast<uint32_t>(b->nb[1]);
                                    bool par_hc = (hc > 1);
                                    for (int di = 0; di < nd && par_hc; ++di) {
                                        for (int si = 0; si < 4 && si < ns; ++si) {
                                            if (ranges_overlap(dsts[di], srcs[si])) { par_hc = false; break; }
                                        }
                                        // Also ensure xn_dst does not overlap r (since other h WGs read r[h])
                                        if (di == 1 && ns > 4 && ranges_overlap(dsts[di], srcs[4])) par_hc = false;
                                    }
                                    ka.hc         = static_cast<uint32_t>(hc) | (par_hc ? 0x80000000u : 0u);
                                    ka.s1         = ggml_get_op_params_f32(n1, 0);
                                    ka.s2         = ggml_get_op_params_f32(n3, 0);
                                    ka.eps        = ggml_get_op_params_f32(n_rms, 0);
                                    ka.w_nb1_norm = (w_norm->ne[1] > 1) ? static_cast<uint32_t>(w_norm->nb[1]) : 0u;
                                    uint64_t ms_q8_va = 0; kiln_gpu_buffer * ms_q8_bo = nullptr; uint32_t ms_q8_st = 0; int ms_q8_slot = -1;
                                    const bool ms_q8_pq = state->prefer_q8_pq;
                                    if (use_q4_dot4_enabled() && nt == 1) {
                                        const uint32_t flat_k = 2048u * static_cast<uint32_t>(hc);
                                        const bool ok_q = ms_q8_pq
                                            ? alloc_q8_pq_slot_locked(state, vaxd, flat_k, 1u, flat_k * 4u, ms_q8_va, ms_q8_bo, ms_q8_st, ms_q8_slot)
                                            : alloc_q8_1_slot_locked(state, vaxd, flat_k, 1u, flat_k * 4u, ms_q8_va, ms_q8_bo, ms_q8_st, ms_q8_slot);
                                        if (ok_q) {
                                            const uint64_t enc_va = ms_q8_pq ? (ms_q8_va | 1ULL) : ms_q8_va;
                                            ka.q8_va_lo = static_cast<uint32_t>(enc_va & 0xffffffffULL);
                                            ka.q8_va_hi = static_cast<uint32_t>(enc_va >> 32);
                                        }
                                    }
                                    const bool can_split_par = !par_hc && hc > 1 && nt == 1 &&
                                        (dsts[0].lo == srcs[4].lo || !ranges_overlap(dsts[0], srcs[4])) &&
                                        !ranges_overlap(dsts[1], srcs[4]);
                                    int rc = 0;
                                    if (can_split_par) {
                                        if (!state->moe_y_scratch_bo) {
                                            ensure_idle_locked(state);
                                            clear_captured_graphs_locked(state);
                                            if (kiln_gpu_buffer_alloc(state->gpu, 65536u, KILN_GPU_HEAP_GTT, &state->moe_y_scratch_bo) != 0) {
                                                return GGML_STATUS_FAILED;
                                            }
                                        }
                                        const uint64_t y_scr_va = kiln_gpu_buffer_address(state->moe_y_scratch_bo);
                                        ggml_kiln::ka_dsv4_moe_wsum_add_mul_sig_t wka = {};
                                        wka.x_va    = vamx;
                                        wka.w_va    = vamw;
                                        wka.a_va    = vaa;
                                        wka.b_va    = vab;
                                        wka.dst_va  = y_scr_va;
                                        wka.ne0     = 2048u;
                                        wka.n_used  = ka.n_used;
                                        wka.x_nb1   = ka.x_nb1;
                                        wka.x_nb2   = ka.x_nb2;
                                        wka.w_nb1   = ka.w_nb1;
                                        wka.a_nb1   = ka.a_nb1;
                                        wka.b_nb0   = ka.b_nb0;
                                        wka.b_nb1   = ka.b_nb1;
                                        wka.dst_nb1 = 8192u;
                                        kiln_gpu_buffer * wbufs[5] = { bomx, bomw, boa, bob, state->moe_y_scratch_bo };
                                        rc = launch_async_locked(state, state->kernels.dsv4_moe_wsum_add_mul_sig_f32,
                                                                 32u, div_ceil_u32(2048u, 128u), 1u,
                                                                 &wka, wbufs, 5u, 4);
                                        if (rc == 0) {
                                            state->cur_barrier = 1;
                                            ggml_kiln::ka_hc_combine_rms_norm_t hka = {};
                                            hka.r_va      = var;
                                            hka.y_va      = y_scr_va;
                                            hka.inj_va    = vai;
                                            hka.w_norm_va = vaw;
                                            hka.r_dst_va  = vard;
                                            hka.xn_dst_va = vaxd;
                                            hka.hc        = static_cast<uint32_t>(hc);
                                            hka.s1        = ka.s1;
                                            hka.s2        = ka.s2;
                                            hka.eps       = ka.eps;
                                            hka.w_nb1     = ka.w_nb1_norm;
                                            hka.q8_va_lo  = ka.q8_va_lo;
                                            hka.q8_va_hi  = ka.q8_va_hi;
                                            kiln_gpu_buffer * hbufs[7] = { bor, state->moe_y_scratch_bo, boi, bow, bord, boxd, ms_q8_bo };
                                            rc = launch_async_locked(state, state->kernels.hc_combine_rms_norm_f32,
                                                                     256u, static_cast<uint32_t>(hc), 1u,
                                                                     &hka, hbufs, ms_q8_bo ? 7u : 6u, 4);
                                        }
                                    } else {
                                        kiln_gpu_buffer * bufs[10] = { bomx, bomw, boa, bob, bor, boi, bow, bord, boxd, ms_q8_bo };
                                        rc = launch_async_locked(state, state->kernels.moe_wsum_shexp_hc_combine_rms_norm_f32,
                                                                 512u, par_hc ? static_cast<uint32_t>(hc) : 1u, static_cast<uint32_t>(nt),
                                                                 &ka, bufs, ms_q8_bo ? 10u : 9u, 4);
                                    }
                                    if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                    if (profile_ops) {
                                        (void) kiln_gpu_flush(state->gpu);
                                        ensure_idle_locked(state);
                                        state->prof_op_ns[GGML_OP_RMS_NORM] += static_cast<uint64_t>(
                                            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                                    }
                                    if (collect_stats || profile_ops) {
                                        state->prof_op_nodes[GGML_OP_RMS_NORM]++;
                                        state->prof_op_launches[GGML_OP_RMS_NORM] += (state->prof_launches - lb);
                                        state->prof_op_barriers[GGML_OP_RMS_NORM] += (state->prof_barriers - bb);
                                    }
                                    if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                                    for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                                    if (ms_q8_slot >= 0) {
                                        if (ms_q8_pq) state->q8_pq_cache[ms_q8_slot].x_va = vaxd;
                                        else          state->q8_1_cache[ms_q8_slot].x_va  = vaxd;
                                        record_dirty_range_locked(state, kiln_va_range{ ms_q8_va, ms_q8_va + ms_q8_st });
                                    }
                                    for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                                    if (sync_op && state->pending_async) ensure_idle_locked(state);
                                    i = k_mul;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // Pattern 13C: MUL(x[ne0, K, T], w[1, K, T]) + K*VIEW + (K-1)*ADD -> dsv4_moe_wsum_f32 (40x/tok on Qwen4!)
            if (!std::getenv("NO_P13C") && node->op == GGML_OP_MUL && node->type == GGML_TYPE_F32 &&
                node->ne[1] >= 2 && node->ne[1] <= 16 && node->ne[3] == 1 &&
                i + 2 * node->ne[1] - 1 < cgraph->n_nodes) {
                const int K = static_cast<int>(node->ne[1]);
                const int total_n = 2 * K; // 1 MUL + K VIEW + (K-1) ADD
                bool chain_ok = true;
                for (int k = 0; k < K && chain_ok; ++k) {
                    const struct ggml_tensor * vn = cgraph->nodes[i + 1 + k];
                    if (vn->op != GGML_OP_VIEW || vn->view_src != node ||
                        vn->view_offs != static_cast<size_t>(k) * node->nb[1] ||
                        vn->ne[0] != node->ne[0] || vn->ne[1] != node->ne[2] ||
                        vn->ne[2] != 1 || vn->ne[3] != 1) {
                        chain_ok = false;
                    }
                }
                for (int a = 0; a < K - 1 && chain_ok; ++a) {
                    const struct ggml_tensor * an = cgraph->nodes[i + 1 + K + a];
                    const struct ggml_tensor * exp_s0 = (a == 0) ? cgraph->nodes[i + 1] : cgraph->nodes[i + K + a];
                    const struct ggml_tensor * exp_s1 = cgraph->nodes[i + 2 + a];
                    if (an->op != GGML_OP_ADD || an->type != GGML_TYPE_F32 ||
                        !((an->src[0] == exp_s0 && an->src[1] == exp_s1) ||
                          (an->src[0] == exp_s1 && an->src[1] == exp_s0))) {
                        chain_ok = false;
                    }
                }
                if (chain_ok) {
                    enum ggml_op ops[32];
                    ops[0] = GGML_OP_MUL;
                    for (int k = 0; k < K; ++k) ops[1 + k] = GGML_OP_VIEW;
                    for (int a = 0; a < K - 1; ++a) ops[1 + K + a] = GGML_OP_ADD;
                    const int out_idx = i + total_n - 1;
                    if (ggml_can_fuse_subgraph(cgraph, i, total_n, ops, &out_idx, 1)) {
                        const struct ggml_tensor * mx = node->src[0];
                        const struct ggml_tensor * mw = node->src[1];
                        const struct ggml_tensor * out_n = cgraph->nodes[i + total_n - 1];
                        if (mx && mw && mx->type == GGML_TYPE_F32 && mw->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(mx) && ggml_is_contiguous(mw) && ggml_is_contiguous(out_n) &&
                            mx->ne[0] == node->ne[0] && mx->ne[1] == K && mx->ne[2] == node->ne[2] && mx->ne[3] == 1 &&
                            mw->ne[0] == 1 && mw->ne[1] == K && mw->ne[2] == node->ne[2] && mw->ne[3] == 1 &&
                            out_n->ne[0] == mx->ne[0] && out_n->ne[1] == mx->ne[2] && out_n->ne[2] == 1 &&
                            fits_u32_size(mx->nb[1]) && fits_u32_size(mx->nb[2]) && fits_u32_size(out_n->nb[1])) {
                            uint64_t vax = 0, vaw = 0, vad = 0;
                            kiln_gpu_buffer * box = nullptr, * bow = nullptr, * bod = nullptr;
                            if (resolve_tensor_va(mx, vax, box) && resolve_tensor_va(mw, vaw, bow) &&
                                resolve_tensor_va(out_n, vad, bod)) {
                                kiln_va_range dsts[1], srcs[2];
                                int nd = 0, ns = 0;
                                if (resolve_tensor_va_range(out_n, dsts[nd])) ++nd;
                                if (resolve_tensor_va_range(mx, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(mw, srcs[ns])) ++ns;
                                bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                                state->cur_barrier = need_barrier ? 1 : 0;
                                state->cur_issued_barrier = false;
                                const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                                std::chrono::steady_clock::time_point t0;
                                if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                                ggml_kiln::ka_dsv4_moe_wsum_t ka = {};
                                ka.x_va    = vax;
                                ka.w_va    = vaw;
                                ka.dst_va  = vad;
                                ka.ne      = static_cast<uint32_t>(mx->ne[0]);
                                ka.n_used  = static_cast<uint32_t>(K);
                                ka.x_nb1   = static_cast<uint32_t>(mx->nb[1]);
                                ka.x_nb2   = static_cast<uint32_t>(mx->nb[2]);
                                ka.w_nb1   = static_cast<uint32_t>(K * sizeof(float));
                                ka.dst_nb1 = static_cast<uint32_t>(out_n->nb[1]);
                                kiln_gpu_buffer * bufs[3] = { box, bow, bod };
                                int rc = launch_async_locked(state, state->kernels.dsv4_moe_wsum_f32, 64u,
                                                             div_ceil_u32(ka.ne, 256u),
                                                             static_cast<uint32_t>(mx->ne[2]),
                                                             &ka, bufs, 3u, 1);
                                if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                if (profile_ops) {
                                    (void) kiln_gpu_flush(state->gpu);
                                    ensure_idle_locked(state);
                                    state->prof_op_ns[GGML_OP_DSV4_MOE_WSUM] += static_cast<uint64_t>(
                                        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                                }
                                if (collect_stats || profile_ops) {
                                    state->prof_op_nodes[GGML_OP_DSV4_MOE_WSUM]++;
                                    state->prof_op_launches[GGML_OP_DSV4_MOE_WSUM] += (state->prof_launches - lb);
                                    state->prof_op_barriers[GGML_OP_DSV4_MOE_WSUM] += (state->prof_barriers - bb);
                                }
                                if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                                for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                                for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                                if (sync_op && state->pending_async) ensure_idle_locked(state);
                                i += total_n - 1;
                                continue;
                            }
                        }
                    }
                }
            }

            // Pattern 13B: DSV4_MOE_WSUM + UNARY(SIGMOID) + MUL + ADD -> dsv4_moe_wsum_add_mul_sig_f32 (40x/tok on Qwen4!)
            if (node->op == GGML_OP_DSV4_MOE_WSUM && i + 3 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 3]->op == GGML_OP_ADD &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_DSV4_MOE_WSUM, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 3 })) {
                const struct ggml_tensor * wsum_n = node;
                const struct ggml_tensor * sig_n  = cgraph->nodes[i + 1];
                const struct ggml_tensor * mul_n  = cgraph->nodes[i + 2];
                const struct ggml_tensor * add_n  = cgraph->nodes[i + 3];
                const struct ggml_tensor * mx = wsum_n->src[0];
                const struct ggml_tensor * mw = wsum_n->src[1];
                const struct ggml_tensor * b  = sig_n->src[0];
                const struct ggml_tensor * a  = (mul_n->src[0] == sig_n) ? mul_n->src[1]
                                              : (mul_n->src[1] == sig_n ? mul_n->src[0] : nullptr);
                const bool add_ok = (add_n->src[0] == wsum_n && add_n->src[1] == mul_n) ||
                                    (add_n->src[0] == mul_n && add_n->src[1] == wsum_n);
                if (add_ok && mx && mw && a && b &&
                    mx->type == GGML_TYPE_F32 && mw->type == GGML_TYPE_F32 &&
                    a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && add_n->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(mx) && ggml_is_contiguous(mw) &&
                    ggml_are_same_shape(a, add_n) &&
                    add_n->ne[0] == mx->ne[0] && add_n->ne[1] == mx->ne[2] &&
                    add_n->ne[2] == 1 && add_n->ne[3] == 1 && b->ne[2] == 1 && b->ne[3] == 1 &&
                    (add_n->ne[0] & 3) == 0 &&
                    (b->ne[0] == 1 || b->ne[0] == add_n->ne[0]) &&
                    (b->ne[1] == 1 || b->ne[1] == add_n->ne[1]) &&
                    a->nb[0] == sizeof(float) && add_n->nb[0] == sizeof(float) &&
                    (b->ne[0] == 1 || b->nb[0] == sizeof(float)) &&
                    fits_u32_size(mx->nb[1]) && fits_u32_size(mx->nb[2]) &&
                    fits_u32_size(mw->nb[1]) && fits_u32_size(a->nb[1]) &&
                    fits_u32_size(b->nb[1]) && fits_u32_size(add_n->nb[1])) {
                    uint64_t vax = 0, vaw = 0, vaa = 0, vab = 0, vad = 0;
                    kiln_gpu_buffer * box = nullptr, * bow = nullptr, * boa = nullptr, * bob = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(mx, vax, box) && resolve_tensor_va(mw, vaw, bow) &&
                        resolve_tensor_va(a, vaa, boa) && resolve_tensor_va(b, vab, bob) &&
                        resolve_tensor_va(add_n, vad, bod)) {
                        kiln_va_range dsts[1], srcs[4];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(add_n, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(mx, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(mw, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(a, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(b, srcs[ns])) ++ns;
                        bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_barrier ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_dsv4_moe_wsum_add_mul_sig_t ka = {};
                        ka.x_va    = vax;
                        ka.w_va    = vaw;
                        ka.a_va    = vaa;
                        ka.b_va    = vab;
                        ka.dst_va  = vad;
                        ka.ne0     = static_cast<uint32_t>(add_n->ne[0]);
                        ka.n_used  = static_cast<uint32_t>(mx->ne[1]);
                        ka.x_nb1   = static_cast<uint32_t>(mx->nb[1]);
                        ka.x_nb2   = static_cast<uint32_t>(mx->nb[2]);
                        ka.w_nb1   = static_cast<uint32_t>(mx->ne[1] * sizeof(float));
                        ka.a_nb1   = static_cast<uint32_t>(a->nb[1]);
                        ka.b_nb0   = (b->ne[0] == 1) ? 0u : static_cast<uint32_t>(b->nb[0]);
                        ka.b_nb1   = (b->ne[1] == 1) ? 0u : static_cast<uint32_t>(b->nb[1]);
                        ka.dst_nb1 = static_cast<uint32_t>(add_n->nb[1]);
                        kiln_gpu_buffer * bufs[5] = { box, bow, boa, bob, bod };
                        int rc = launch_async_locked(state, state->kernels.dsv4_moe_wsum_add_mul_sig_f32, 32u,
                                                     div_ceil_u32(ka.ne0, 128u),
                                                     static_cast<uint32_t>(add_n->ne[1]),
                                                     &ka, bufs, 5u, 1);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_ADD] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_ADD]++;
                            state->prof_op_launches[GGML_OP_ADD] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_ADD] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 3;
                        continue;
                    }
                }
            }

            // Pattern 13A: UNARY(SIGMOID) + MUL + ADD -> add_mul_sig_f32 (dst = c + a * sigmoid(b), 40x/tok on Qwen4 shexp!)
            if (node->op == GGML_OP_UNARY && i + 2 < cgraph->n_nodes &&
                ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 2 })) {
                const struct ggml_tensor * sig_n = node;
                const struct ggml_tensor * mul_n = cgraph->nodes[i + 1];
                const struct ggml_tensor * add_n = cgraph->nodes[i + 2];
                const struct ggml_tensor * b = sig_n->src[0];
                const struct ggml_tensor * a = (mul_n->src[0] == sig_n) ? mul_n->src[1]
                                             : (mul_n->src[1] == sig_n ? mul_n->src[0] : nullptr);
                const struct ggml_tensor * c = (add_n->src[0] == mul_n) ? add_n->src[1]
                                             : (add_n->src[1] == mul_n ? add_n->src[0] : nullptr);
                if (a && b && c &&
                    a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                    c->type == GGML_TYPE_F32 && add_n->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(a, add_n) && ggml_are_same_shape(c, add_n) &&
                    add_n->ne[2] == 1 && add_n->ne[3] == 1 && b->ne[2] == 1 && b->ne[3] == 1 &&
                    (add_n->ne[0] & 3) == 0 &&
                    (b->ne[0] == 1 || b->ne[0] == add_n->ne[0]) &&
                    (b->ne[1] == 1 || b->ne[1] == add_n->ne[1]) &&
                    a->nb[0] == sizeof(float) && c->nb[0] == sizeof(float) && add_n->nb[0] == sizeof(float) &&
                    (b->ne[0] == 1 || b->nb[0] == sizeof(float)) &&
                    fits_u32_size(a->nb[1]) && fits_u32_size(b->nb[1]) &&
                    fits_u32_size(c->nb[1]) && fits_u32_size(add_n->nb[1])) {
                    uint64_t vaa = 0, vab = 0, vac = 0, vad = 0;
                    kiln_gpu_buffer * boa = nullptr, * bob = nullptr, * boc = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(a, vaa, boa) && resolve_tensor_va(b, vab, bob) &&
                        resolve_tensor_va(c, vac, boc) && resolve_tensor_va(add_n, vad, bod)) {
                        kiln_va_range dsts[1], srcs[3];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(add_n, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(a, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(b, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(c, srcs[ns])) ++ns;
                        bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_barrier ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_add_mul_sig_t ka = {};
                        ka.a_va   = vaa;
                        ka.b_va   = vab;
                        ka.c_va   = vac;
                        ka.dst_va = vad;
                        ka.ne0    = static_cast<uint32_t>(add_n->ne[0]);
                        ka.nb_a1  = static_cast<uint32_t>(a->nb[1]);
                        ka.nb_b0  = (b->ne[0] == 1) ? 0u : static_cast<uint32_t>(b->nb[0]);
                        ka.nb_b1  = (b->ne[1] == 1) ? 0u : static_cast<uint32_t>(b->nb[1]);
                        ka.nb_c1  = static_cast<uint32_t>(c->nb[1]);
                        ka.nb_d1  = static_cast<uint32_t>(add_n->nb[1]);
                        kiln_gpu_buffer * bufs[4] = { boa, bob, boc, bod };
                        int rc = launch_async_locked(state, state->kernels.add_mul_sig_f32, 64u,
                                                     div_ceil_u32(ka.ne0, 256u),
                                                     static_cast<uint32_t>(add_n->ne[1]),
                                                     &ka, bufs, 4u, 1);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_ADD] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_ADD]++;
                            state->prof_op_launches[GGML_OP_ADD] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_ADD] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 2;
                        continue;
                    }
                }
            }

            // Pattern 13: UNARY(SIGMOID) + MUL -> bin_2d_f32 op_code=11 (src0 * sigmoid(src1), 80x/tok on Qwen4!)
            if (node->op == GGML_OP_UNARY && i + 1 < cgraph->n_nodes &&
                ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { i + 1 })) {
                const struct ggml_tensor * sig_n = node;
                const struct ggml_tensor * mul_n = cgraph->nodes[i + 1];
                const struct ggml_tensor * b = sig_n->src[0];
                const struct ggml_tensor * a = (mul_n->src[0] == sig_n) ? mul_n->src[1]
                                             : (mul_n->src[1] == sig_n ? mul_n->src[0] : nullptr);
                if (a && b && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && mul_n->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(a, mul_n) && a->ne[3] == 1 && b->ne[3] == 1 &&
                    (b->ne[0] == 1 || b->ne[0] == mul_n->ne[0]) &&
                    (b->ne[1] == 1 || b->ne[1] == mul_n->ne[1]) &&
                    (b->ne[2] == 1 || b->ne[2] == mul_n->ne[2]) &&
                    fits_u32_size(a->nb[0]) && fits_u32_size(a->nb[1]) && fits_u32_size(a->nb[2]) &&
                    fits_u32_size(b->nb[0]) && fits_u32_size(b->nb[1]) && fits_u32_size(b->nb[2]) &&
                    fits_u32_size(mul_n->nb[0]) && fits_u32_size(mul_n->nb[1]) && fits_u32_size(mul_n->nb[2])) {
                    uint64_t vaa = 0, vab = 0, vad = 0;
                    kiln_gpu_buffer * boa = nullptr, * bob = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(a, vaa, boa) && resolve_tensor_va(b, vab, bob) &&
                        resolve_tensor_va(mul_n, vad, bod)) {
                        kiln_va_range dsts[1], srcs[2];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(mul_n, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(a, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(b, srcs[ns])) ++ns;
                        bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_barrier ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_bin_2d_t ka = {};
                        ka.src0_va = vaa;
                        ka.src1_va = vab;
                        ka.dst_va  = vad;
                        ka.ne0     = static_cast<uint32_t>(mul_n->ne[0]);
                        ka.nb00    = static_cast<uint32_t>(a->nb[0]);
                        ka.nb01    = static_cast<uint32_t>(a->nb[1]);
                        ka.nb10    = (b->ne[0] == 1) ? 0u : static_cast<uint32_t>(b->nb[0]);
                        ka.nb11    = (b->ne[1] == 1) ? 0u : static_cast<uint32_t>(b->nb[1]);
                        ka.nb0     = static_cast<uint32_t>(mul_n->nb[0]);
                        ka.nb1     = static_cast<uint32_t>(mul_n->nb[1]);
                        ka.op_code = 11u; // bit3(8) + 3 -> MUL_SIGMOID: src0 * sigmoid(src1)
                        ka.nb02    = static_cast<uint32_t>(a->nb[2]);
                        ka.nb12    = (b->ne[2] == 1) ? 0u : static_cast<uint32_t>(b->nb[2]);
                        ka.nb2     = static_cast<uint32_t>(mul_n->nb[2]);
                        kiln_gpu_buffer * bufs[3] = { boa, bob, bod };
                        const bool use_vec4 = ((ka.ne0 & 3u) == 0u) &&
                                              ka.nb00 == sizeof(float) && ka.nb0 == sizeof(float) &&
                                              (ka.nb10 == sizeof(float) || ka.nb10 == 0u);
                        int rc = launch_async_locked(state, use_vec4 ? state->kernels.bin_2d_vec4_f32 : state->kernels.bin_2d_f32, 64u,
                                                     use_vec4 ? div_ceil_u32(ka.ne0, 256u) : div_ceil_u32(ka.ne0, 64u),
                                                     static_cast<uint32_t>(mul_n->ne[1]),
                                                     &ka, bufs, 3u, 1,
                                                     static_cast<uint32_t>(mul_n->ne[2]));
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_MUL] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_MUL]++;
                            state->prof_op_launches[GGML_OP_MUL] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_MUL] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 1;
                        continue;
                    }
                }
            }

            // Pattern 14: MUL_MAT_ID(down_exps, Q8_0) + DSV4_MOE_WSUM (disabled: n_tok==1 uses parallel
            // grid_y=n_used, n_tok 2..7 uses expert-batched mul_mat_id_t8_q8_0, n_tok>=8 uses WMMA t32!)
            if (false && node->op == GGML_OP_MUL_MAT_ID && i + 1 < cgraph->n_nodes &&
                node->ne[2] >= 2 && node->ne[2] < 8 &&
                cgraph->nodes[i + 1]->op == GGML_OP_DSV4_MOE_WSUM &&
                ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_DSV4_MOE_WSUM })) {
                const struct ggml_tensor * mm = node;
                const struct ggml_tensor * ws = cgraph->nodes[i + 1];
                const struct ggml_tensor * src0 = mm->src[0];
                const struct ggml_tensor * src1 = mm->src[1];
                const struct ggml_tensor * ids  = mm->src[2];
                const struct ggml_tensor * w    = ws->src[1];
                if (ws->src[0] == mm && src0 && src1 && ids && w &&
                    src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 &&
                    ids->type == GGML_TYPE_I32 && w->type == GGML_TYPE_F32 && ws->type == GGML_TYPE_F32 &&
                    mm->ne[3] == 1 && ws->ne[2] == 1 && ws->ne[3] == 1 &&
                    ggml_is_contiguous(w) &&
                    fits_u32_size(src0->nb[1]) && fits_u32_size(src0->nb[2]) &&
                    fits_u32_size(src1->nb[1]) && fits_u32_size(src1->nb[2]) &&
                    fits_u32_size(ids->nb[0]) && fits_u32_size(ids->nb[1]) &&
                    fits_u32_size(ws->nb[1])) {
                    uint64_t va0 = 0, va1 = 0, vai = 0, vaw = 0, vad = 0;
                    kiln_gpu_buffer * bo0 = nullptr, * bo1 = nullptr, * boi = nullptr, * bow = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(src0, va0, bo0) && resolve_tensor_va(src1, va1, bo1) &&
                        resolve_tensor_va(ids, vai, boi) && resolve_tensor_va(w, vaw, bow) &&
                        resolve_tensor_va(ws, vad, bod)) {
                        kiln_va_range dsts[1], srcs[4];
                        int nd = 0, ns = 0;
                        if (resolve_tensor_va_range(ws, dsts[nd])) ++nd;
                        if (resolve_tensor_va_range(src0, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(src1, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(ids, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(w, srcs[ns])) ++ns;
                        bool need_barrier = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                        state->cur_barrier = need_barrier ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        const uint32_t N      = static_cast<uint32_t>(mm->ne[0]);
                        const uint32_t n_used = static_cast<uint32_t>(mm->ne[1]);
                        const uint32_t n_tok  = static_cast<uint32_t>(mm->ne[2]);
                        ggml_kiln::ka_mul_mat_id_wsum_t ka = {};
                        ka.src0_va  = va0;
                        ka.src1_va  = va1;
                        ka.ids_va   = vai;
                        ka.w_va     = vaw;
                        ka.dst_va   = vad;
                        ka.K        = static_cast<uint32_t>(src0->ne[0] / 32);
                        ka.N        = N;
                        ka.n_expert = static_cast<uint32_t>(src0->ne[2]);
                        ka.n_used   = n_used;
                        ka.n_x      = static_cast<uint32_t>(src1->ne[1]);
                        ka.nb01     = static_cast<uint32_t>(src0->nb[1]);
                        ka.nb02     = static_cast<uint32_t>(src0->nb[2]);
                        ka.nb11     = static_cast<uint32_t>(src1->nb[1]);
                        ka.nb12     = static_cast<uint32_t>(src1->nb[2]);
                        ka.ids_nb0  = static_cast<uint32_t>(ids->nb[0]);
                        ka.ids_nb1  = static_cast<uint32_t>(ids->nb[1]);
                        ka.w_nb1    = n_used * static_cast<uint32_t>(sizeof(float));
                        ka.dst_nb1  = static_cast<uint32_t>(ws->nb[1]);
                        kiln_gpu_buffer * bufs[5] = { bo0, bo1, boi, bow, bod };
                        int rc = launch_async_locked(state, state->kernels.mul_mat_id_wsum_q8_0, 128u,
                                                     div_ceil_u32(N, 4u), n_tok, &ka, bufs, 5u, 4);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_MUL_MAT_ID] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_MUL_MAT_ID]++;
                            state->prof_op_launches[GGML_OP_MUL_MAT_ID] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_MUL_MAT_ID] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 1;
                        continue;
                    }
                }
            }

            // Pattern 15: FLUTE_LUT_MUL_MAT[_ID] + SPARSE_CSR_MUL_MAT[_ID] + ADD -> fused FLUTE+CSR
            if ((node->op == GGML_OP_FLUTE_LUT_MUL_MAT || node->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID) &&
                i + 2 < cgraph->n_nodes &&
                ((node->op == GGML_OP_FLUTE_LUT_MUL_MAT && cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT) ||
                 (node->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID && cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID)) &&
                cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                ggml_can_fuse_subgraph(cgraph, i, { node->op, cgraph->nodes[i + 1]->op, GGML_OP_ADD }, { i + 2 })) {
                const struct ggml_tensor * csr_n = cgraph->nodes[i + 1];
                const struct ggml_tensor * add_n = cgraph->nodes[i + 2];
                const bool is_id = (node->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID);
                const bool add_ok = ((add_n->src[0] == node && add_n->src[1] == csr_n) ||
                                     (add_n->src[0] == csr_n && add_n->src[1] == node));
                const bool x_ok   = (csr_n->src[3] == node->src[3]) &&
                                    (!is_id || csr_n->src[4] == node->src[4]) &&
                                    ggml_are_same_shape(node, add_n) &&
                                    ggml_are_same_shape(csr_n, add_n) &&
                                    add_n->type == GGML_TYPE_F32 &&
                                    ggml_is_contiguous(add_n);
                if (add_ok && x_ok) {
                    kiln_va_range dst_r = { 0u, 0u };
                    const bool have_d = resolve_tensor_va_range(add_n, dst_r);
                    kiln_va_range srcs[10];
                    int ns = 0;
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (node->src[s] && resolve_tensor_va_range(node->src[s], srcs[ns])) ++ns;
                    }
                    for (int s = 0; s < 3; ++s) {
                        if (csr_n->src[s] && resolve_tensor_va_range(csr_n->src[s], srcs[ns])) ++ns;
                    }
                    bool need_b = force_barrier || check_hazard_ranges(state, &dst_r, have_d ? 1 : 0, srcs, ns);
                    if (!need_b && state->svdq_z_bo) {
                        int32_t op_p[3] = { 0, 0, 0 };
                        std::memcpy(op_p, node->op_params, sizeof(op_p));
                        if (op_p[2] > 0) {
                            kiln_va_range z_rng = {
                                kiln_gpu_buffer_address(state->svdq_z_bo),
                                kiln_gpu_buffer_address(state->svdq_z_bo) + state->svdq_z_sz
                            };
                            need_b = check_hazard_ranges(state, &z_rng, 1, nullptr, 0);
                        }
                    }
                    state->cur_barrier = need_b ? 1 : 0;
                    state->cur_issued_barrier = false;
                    const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                    std::chrono::steady_clock::time_point t0;
                    if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }
                    enum ggml_status st = dispatch_flute_locked(state, node, csr_n, add_n);
                    if (st != GGML_STATUS_SUCCESS) { ensure_idle_locked(state); return st; }
                    if (profile_ops) {
                        (void) kiln_gpu_flush(state->gpu);
                        ensure_idle_locked(state);
                        state->prof_op_ns[node->op] += static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                    }
                    if (collect_stats || profile_ops) {
                        state->prof_op_nodes[node->op]++;
                        state->prof_op_launches[node->op] += (state->prof_launches - lb);
                        state->prof_op_barriers[node->op] += (state->prof_barriers - bb);
                    }
                    if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                    if (have_d) record_dirty_range_locked(state, dst_r);
                    for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                    if (state->svdq_z_bo) {
                        int32_t op_p[3] = { 0, 0, 0 };
                        std::memcpy(op_p, node->op_params, sizeof(op_p));
                        if (op_p[2] > 0) {
                            record_dirty_range_locked(state, {
                                kiln_gpu_buffer_address(state->svdq_z_bo),
                                kiln_gpu_buffer_address(state->svdq_z_bo) + state->svdq_z_sz
                            });
                        }
                    }
                    if (sync_op && state->pending_async) ensure_idle_locked(state);
                    i += 2;
                    continue;
                }
            }

            // Pattern 16: QTIP_MUL_MAT[_ID] + SPARSE_CSR_MUL_MAT[_ID] + ADD -> fused QTIP+CSR
            if ((node->op == GGML_OP_QTIP_MUL_MAT || node->op == GGML_OP_QTIP_MUL_MAT_ID) &&
                i + 2 < cgraph->n_nodes &&
                ((node->op == GGML_OP_QTIP_MUL_MAT && cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT) ||
                 (node->op == GGML_OP_QTIP_MUL_MAT_ID && cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID)) &&
                cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                ggml_can_fuse_subgraph(cgraph, i, { node->op, cgraph->nodes[i + 1]->op, GGML_OP_ADD }, { i + 2 })) {
                const struct ggml_tensor * csr_n = cgraph->nodes[i + 1];
                const struct ggml_tensor * add_n = cgraph->nodes[i + 2];
                const bool is_id = (node->op == GGML_OP_QTIP_MUL_MAT_ID);
                const bool add_ok = ((add_n->src[0] == node && add_n->src[1] == csr_n) ||
                                     (add_n->src[0] == csr_n && add_n->src[1] == node));
                const bool x_ok   = (csr_n->src[3] == node->src[4]) &&
                                    (!is_id || csr_n->src[4] == node->src[5]) &&
                                    ggml_are_same_shape(node, add_n) &&
                                    ggml_are_same_shape(csr_n, add_n) &&
                                    add_n->type == GGML_TYPE_F32 &&
                                    ggml_is_contiguous(add_n);
                if (add_ok && x_ok) {
                    kiln_va_range dst_r = { 0u, 0u };
                    const bool have_d = resolve_tensor_va_range(add_n, dst_r);
                    kiln_va_range srcs[10];
                    int ns = 0;
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (node->src[s] && resolve_tensor_va_range(node->src[s], srcs[ns])) ++ns;
                    }
                    for (int s = 0; s < 3; ++s) {
                        if (csr_n->src[s] && resolve_tensor_va_range(csr_n->src[s], srcs[ns])) ++ns;
                    }
                    bool need_b = force_barrier || check_hazard_ranges(state, &dst_r, have_d ? 1 : 0, srcs, ns);
                    state->cur_barrier = need_b ? 1 : 0;
                    state->cur_issued_barrier = false;
                    const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                    std::chrono::steady_clock::time_point t0;
                    if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }
                    enum ggml_status st = dispatch_qtip_locked(state, node, csr_n, add_n);
                    if (st != GGML_STATUS_SUCCESS) { ensure_idle_locked(state); return st; }
                    if (profile_ops) {
                        (void) kiln_gpu_flush(state->gpu);
                        ensure_idle_locked(state);
                        state->prof_op_ns[node->op] += static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                    }
                    if (collect_stats || profile_ops) {
                        state->prof_op_nodes[node->op]++;
                        state->prof_op_launches[node->op] += (state->prof_launches - lb);
                        state->prof_op_barriers[node->op] += (state->prof_barriers - bb);
                    }
                    if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                    if (have_d) record_dirty_range_locked(state, dst_r);
                    for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                    if (sync_op && state->pending_async) ensure_idle_locked(state);
                    i += 2;
                    continue;
                }
            }

            // Pattern 17: SUPER_EXPERT_ROUTE(mode=1) + MUL + SCALE(-1,+1) + MUL + ADD -> super_expert_blend_f32
            if (node->op == GGML_OP_SUPER_EXPERT_ROUTE && i + 4 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 2]->op == GGML_OP_SCALE &&
                cgraph->nodes[i + 3]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 4]->op == GGML_OP_ADD &&
                ggml_can_fuse_subgraph(cgraph, i,
                    { GGML_OP_SUPER_EXPERT_ROUTE, GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_MUL, GGML_OP_ADD },
                    { i + 4 })) {
                int32_t mode = 0;
                std::memcpy(&mode, node->op_params, sizeof(mode));
                const struct ggml_tensor * n1 = cgraph->nodes[i + 1];
                const struct ggml_tensor * n2 = cgraph->nodes[i + 2];
                const struct ggml_tensor * n3 = cgraph->nodes[i + 3];
                const struct ggml_tensor * n4 = cgraph->nodes[i + 4];
                const struct ggml_tensor * y_se  = (n1->src[1] == node) ? n1->src[0] : (n1->src[0] == node ? n1->src[1] : nullptr);
                const struct ggml_tensor * y_low = (n3->src[1] == n2)   ? n3->src[0] : (n3->src[0] == n2   ? n3->src[1] : nullptr);
                if (mode == 1 && n2->src[0] == node &&
                    ggml_get_op_params_f32(n2, 0) == -1.0f && ggml_get_op_params_f32(n2, 1) == 1.0f &&
                    y_se && y_low &&
                    ((n4->src[0] == n1 && n4->src[1] == n3) || (n4->src[0] == n3 && n4->src[1] == n1)) &&
                    y_se->type == GGML_TYPE_F32 && y_low->type == GGML_TYPE_F32 && n4->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(y_se) && ggml_is_contiguous(y_low) && ggml_is_contiguous(n4) &&
                    ggml_are_same_shape(y_se, y_low) && ggml_are_same_shape(y_se, n4) &&
                    n4->ne[1] == node->src[0]->ne[0] && n4->ne[2] == node->src[0]->ne[1] && n4->ne[3] == 1) {
                    const struct ggml_tensor * ids_t = node->src[0];
                    const struct ggml_tensor * se_t  = node->src[1];
                    uint64_t vaids = 0, vase = 0, vayse = 0, vaylo = 0, vad = 0;
                    kiln_gpu_buffer * boids = nullptr, * bose = nullptr, * boyse = nullptr, * boylo = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(ids_t, vaids, boids) && resolve_tensor_va(se_t, vase, bose) &&
                        resolve_tensor_va(y_se, vayse, boyse) && resolve_tensor_va(y_low, vaylo, boylo) &&
                        resolve_tensor_va(n4, vad, bod)) {
                        kiln_va_range dst_r = { 0u, 0u };
                        const bool have_d = resolve_tensor_va_range(n4, dst_r);
                        kiln_va_range srcs[4];
                        int ns = 0;
                        if (resolve_tensor_va_range(ids_t, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(se_t,  srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(y_se,  srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(y_low, srcs[ns])) ++ns;
                        bool need_b = force_barrier || check_hazard_ranges(state, &dst_r, have_d ? 1 : 0, srcs, ns);
                        state->cur_barrier = need_b ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_super_expert_blend_t ka = {};
                        ka.ids_va   = vaids;
                        ka.se_va    = vase;
                        ka.y_se_va  = vayse;
                        ka.y_low_va = vaylo;
                        ka.dst_va   = vad;
                        ka.d_out    = static_cast<uint32_t>(n4->ne[0]);
                        ka.n_se     = static_cast<uint32_t>(se_t->ne[0]);
                        ka.ids_nb0  = static_cast<uint32_t>(ids_t->nb[0]);
                        ka.ids_nb1  = static_cast<uint32_t>(ids_t->nb[1]);
                        ka.y_nb1    = static_cast<uint32_t>(n4->nb[1]);
                        ka.y_nb2    = static_cast<uint32_t>(n4->nb[2]);
                        kiln_gpu_buffer * bufs[5] = { boids, bose, boyse, boylo, bod };
                        int rc = launch_async_locked(state, state->kernels.super_expert_blend_f32,
                                                     64u, div_ceil_u32(ka.d_out, 256u),
                                                     static_cast<uint32_t>(n4->ne[1]),
                                                     &ka, bufs, 5u, 4, static_cast<uint32_t>(n4->ne[2]));
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_SUPER_EXPERT_ROUTE] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_SUPER_EXPERT_ROUTE]++;
                            state->prof_op_launches[GGML_OP_SUPER_EXPERT_ROUTE] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_SUPER_EXPERT_ROUTE] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        if (have_d) record_dirty_range_locked(state, dst_r);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 4;
                        continue;
                    }
                }
            }

            // Pattern 18: ZAYA_RES_SCALE: ADD(h, hb) + MUL(., hs) + ADD(r, rb) + MUL(., rs) + ADD -> zaya_res_scale_f32
            if (node->op == GGML_OP_ADD && i + 4 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                cgraph->nodes[i + 3]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 4]->op == GGML_OP_ADD &&
                ggml_can_fuse_subgraph(cgraph, i,
                    { GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD },
                    { i + 4 })) {
                const struct ggml_tensor * n0 = node;
                const struct ggml_tensor * n1 = cgraph->nodes[i + 1];
                const struct ggml_tensor * n2 = cgraph->nodes[i + 2];
                const struct ggml_tensor * n3 = cgraph->nodes[i + 3];
                const struct ggml_tensor * n4 = cgraph->nodes[i + 4];
                const struct ggml_tensor * h  = n0->src[0];
                const struct ggml_tensor * hb = n0->src[1];
                const struct ggml_tensor * hs = (n1->src[0] == n0) ? n1->src[1] : (n1->src[1] == n0 ? n1->src[0] : nullptr);
                const struct ggml_tensor * r  = n2->src[0];
                const struct ggml_tensor * rb = n2->src[1];
                const struct ggml_tensor * rs = (n3->src[0] == n2) ? n3->src[1] : (n3->src[1] == n2 ? n3->src[0] : nullptr);
                if (hs && rs &&
                    ((n4->src[0] == n1 && n4->src[1] == n3) || (n4->src[0] == n3 && n4->src[1] == n1)) &&
                    h->type == GGML_TYPE_F32 && r->type == GGML_TYPE_F32 &&
                    hb->type == GGML_TYPE_F32 && hs->type == GGML_TYPE_F32 &&
                    rb->type == GGML_TYPE_F32 && rs->type == GGML_TYPE_F32 && n4->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(h) && ggml_is_contiguous(r) && ggml_is_contiguous(n4) &&
                    ggml_is_contiguous(hb) && ggml_is_contiguous(hs) &&
                    ggml_is_contiguous(rb) && ggml_is_contiguous(rs) &&
                    ggml_are_same_shape(h, r) && ggml_are_same_shape(h, n4) &&
                    n4->ne[2] == 1 && n4->ne[3] == 1 &&
                    hb->ne[0] == n4->ne[0] && hb->ne[1] == 1 && hb->ne[2] == 1 && hb->ne[3] == 1 &&
                    hs->ne[0] == n4->ne[0] && hs->ne[1] == 1 && hs->ne[2] == 1 && hs->ne[3] == 1 &&
                    rb->ne[0] == n4->ne[0] && rb->ne[1] == 1 && rb->ne[2] == 1 && rb->ne[3] == 1 &&
                    rs->ne[0] == n4->ne[0] && rs->ne[1] == 1 && rs->ne[2] == 1 && rs->ne[3] == 1) {
                    uint64_t vah = 0, var = 0, vahb = 0, vahs = 0, varb = 0, vars = 0, vad = 0;
                    kiln_gpu_buffer * boh = nullptr, * bor = nullptr, * bohb = nullptr, * bohs = nullptr, * borb = nullptr, * bors = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(h, vah, boh) && resolve_tensor_va(r, var, bor) &&
                        resolve_tensor_va(hb, vahb, bohb) && resolve_tensor_va(hs, vahs, bohs) &&
                        resolve_tensor_va(rb, varb, borb) && resolve_tensor_va(rs, vars, bors) &&
                        resolve_tensor_va(n4, vad, bod)) {
                        kiln_va_range dst_r = { 0u, 0u };
                        const bool have_d = resolve_tensor_va_range(n4, dst_r);
                        kiln_va_range srcs[6];
                        int ns = 0;
                        if (resolve_tensor_va_range(h,  srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(r,  srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(hb, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(hs, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(rb, srcs[ns])) ++ns;
                        if (resolve_tensor_va_range(rs, srcs[ns])) ++ns;
                        bool need_b = force_barrier || check_hazard_ranges(state, &dst_r, have_d ? 1 : 0, srcs, ns);
                        state->cur_barrier = need_b ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_zaya_res_scale_t ka = {};
                        ka.h_va   = vah;
                        ka.r_va   = var;
                        ka.hb_va  = vahb;
                        ka.hs_va  = vahs;
                        ka.rb_va  = varb;
                        ka.rs_va  = vars;
                        ka.dst_va = vad;
                        ka.ne0    = static_cast<uint32_t>(n4->ne[0]);
                        ka.nb1    = static_cast<uint32_t>(n4->nb[1]);
                        kiln_gpu_buffer * bufs[7] = { boh, bor, bohb, bohs, borb, bors, bod };
                        int rc = launch_async_locked(state, state->kernels.zaya_res_scale_f32,
                                                     64u, div_ceil_u32(ka.ne0, 64u),
                                                     static_cast<uint32_t>(n4->ne[1]),
                                                     &ka, bufs, 7u, 4);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_ADD] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_ADD]++;
                            state->prof_op_launches[GGML_OP_ADD] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_ADD] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        if (have_d) record_dirty_range_locked(state, dst_r);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 4;
                        continue;
                    }
                }
            }

            // Pattern 19B: (BITCOS|QTIP)_MUL_MAT_ID[+CSR+ADD] + SUPER_EXPERT_ROUTE(0) + MUL_MAT_ID(BF16/F16/Q4_K/Q6_K/Q8_0) +
            //              SUPER_EXPERT_ROUTE(1) + MUL + SCALE(-1,+1) + MUL + ADD
            // Fused in-place Super-Expert overwrite: eliminates super_expert_blend_f32
            // AND skips ~95% non-SE zeroing in MUL_MAT_ID!
            if (node->op == GGML_OP_BITCOS_MUL_MAT_ID || node->op == GGML_OP_QTIP_MUL_MAT_ID) {
                const bool is_qtip = (node->op == GGML_OP_QTIP_MUL_MAT_ID);
                const bool has_csr = (i + 2 < cgraph->n_nodes &&
                                      cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                                      cgraph->nodes[i + 2]->op == GGML_OP_ADD);
                const int p_se = has_csr ? (i + 3) : (i + 1);
                if (p_se + 6 < cgraph->n_nodes &&
                    cgraph->nodes[p_se + 0]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                    cgraph->nodes[p_se + 1]->op == GGML_OP_MUL_MAT_ID &&
                    cgraph->nodes[p_se + 2]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                    cgraph->nodes[p_se + 3]->op == GGML_OP_MUL &&
                    cgraph->nodes[p_se + 4]->op == GGML_OP_SCALE &&
                    cgraph->nodes[p_se + 5]->op == GGML_OP_MUL &&
                    cgraph->nodes[p_se + 6]->op == GGML_OP_ADD) {
                    int idxs10[10];
                    ggml_op ops10[10];
                    const int n_all = (p_se + 7) - i;
                    for (int q = 0; q < n_all; ++q) {
                        idxs10[q] = i + q;
                        ops10[q]  = cgraph->nodes[i + q]->op;
                    }
                    const int out_idx = p_se + 6;
                    if (ggml_can_fuse_subgraph_ext(cgraph, idxs10, n_all, ops10, &out_idx, 1)) {
                        const ggml_tensor * csr_n    = has_csr ? cgraph->nodes[i + 1] : nullptr;
                        const ggml_tensor * y_low    = has_csr ? cgraph->nodes[i + 2] : node;
                        const ggml_tensor * se_slot  = cgraph->nodes[p_se + 0];
                        const ggml_tensor * y_se     = cgraph->nodes[p_se + 1];
                        const ggml_tensor * se_mask  = cgraph->nodes[p_se + 2];
                        const ggml_tensor * m_se     = cgraph->nodes[p_se + 3];
                        const ggml_tensor * inv_mask = cgraph->nodes[p_se + 4];
                        const ggml_tensor * m_low    = cgraph->nodes[p_se + 5];
                        ggml_tensor       * out_add  = cgraph->nodes[p_se + 6];
                        const int32_t m0 = ggml_get_op_params_i32(se_slot, 0);
                        const int32_t m1 = ggml_get_op_params_i32(se_mask, 0);
                        const float   sc = ggml_get_op_params_f32(inv_mask, 0);
                        const float   sb = ggml_get_op_params_f32(inv_mask, 1);
                        const ggml_tensor * se_w = y_se->src[0];
                        const ggml_tensor * x_t  = node->src[4];
                        const ggml_tensor * ids_t = node->src[5];
                        const bool csr_ok = (!has_csr) ||
                            (((y_low->src[0] == node && y_low->src[1] == csr_n) ||
                              (y_low->src[0] == csr_n && y_low->src[1] == node)) &&
                             csr_n->src[3] == x_t && csr_n->src[4] == ids_t &&
                             ggml_are_same_shape(node, y_low) && ggml_are_same_shape(csr_n, y_low));
                        const bool se_is_16b = se_w && (se_w->type == GGML_TYPE_BF16 || se_w->type == GGML_TYPE_F16) &&
                                               ((se_w->ne[0] % 16) == 0);
                        const bool se_is_q   = se_w && (
                            (se_w->type == GGML_TYPE_Q4_K && (se_w->ne[0] % 256) == 0) ||
                        (se_w->type == GGML_TYPE_PQ4_1 && (se_w->ne[0] % 128) == 0) ||
                            (se_w->type == GGML_TYPE_PQ4_1 && (se_w->ne[0] % 128) == 0) ||
                            (se_w->type == GGML_TYPE_Q6_K && (se_w->ne[0] % 256) == 0) ||
                            (se_w->type == GGML_TYPE_Q8_0 && (se_w->ne[0] % 32)  == 0));
                        const bool se_type_ok = se_is_16b || se_is_q;
                        const bool ok =
                            csr_ok && se_type_ok && m0 == 0 && m1 == 1 && sc == -1.0f && sb == 1.0f &&
                            se_slot->src[0] == ids_t && se_mask->src[0] == ids_t &&
                            se_mask->src[1] == se_slot->src[1] &&
                            y_se->src[1] == x_t && y_se->src[2] == se_slot &&
                            inv_mask->src[0] == se_mask &&
                            ((m_se->src[0] == y_se && m_se->src[1] == se_mask) || (m_se->src[1] == y_se && m_se->src[0] == se_mask)) &&
                            ((m_low->src[0] == y_low && m_low->src[1] == inv_mask) || (m_low->src[1] == y_low && m_low->src[0] == inv_mask)) &&
                            ((out_add->src[0] == m_se && out_add->src[1] == m_low) || (out_add->src[1] == m_se && out_add->src[0] == m_low)) &&
                            out_add->type == GGML_TYPE_F32 && ggml_is_contiguous(out_add) &&
                            ggml_are_same_shape(node, out_add) && ggml_are_same_shape(y_se, out_add) &&
                            out_add->ne[3] == 1 &&
                            out_add->data != x_t->data && out_add->data != ids_t->data && out_add->data != se_slot->data;
                        if (ok) {
                            uint64_t va_sew = 0, va_x = 0, va_ids = 0, va_seids = 0, va_seslot = 0, va_out = 0;
                            kiln_gpu_buffer *bo_sew=nullptr,*bo_x=nullptr,*bo_ids=nullptr,*bo_seids=nullptr,*bo_seslot=nullptr,*bo_out=nullptr;
                            if (resolve_tensor_va(se_w, va_sew, bo_sew) &&
                                resolve_tensor_va(x_t, va_x, bo_x) &&
                                resolve_tensor_va(ids_t, va_ids, bo_ids) &&
                                resolve_tensor_va(se_slot->src[1], va_seids, bo_seids) &&
                                resolve_tensor_va(se_slot, va_seslot, bo_seslot) &&
                                resolve_tensor_va(out_add, va_out, bo_out)) {
                                kiln_va_range dsts[2], srcs[12];
                                int nd = 0, ns = 0;
                                if (resolve_tensor_va_range(out_add, dsts[nd])) ++nd;
                                if (resolve_tensor_va_range(se_slot, dsts[nd])) ++nd;
                                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                    if (node->src[s] && resolve_tensor_va_range(node->src[s], srcs[ns])) ++ns;
                                }
                                if (has_csr) {
                                    for (int s = 0; s < 3; ++s) {
                                        if (csr_n->src[s] && resolve_tensor_va_range(csr_n->src[s], srcs[ns])) ++ns;
                                    }
                                }
                                if (resolve_tensor_va_range(se_w, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(se_slot->src[1], srcs[ns])) ++ns;
                                bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                                state->cur_barrier = need_b ? 1 : 0;
                                state->cur_issued_barrier = false;
                                const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                                std::chrono::steady_clock::time_point t0;
                                if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                                // 1) BITCOS/QTIP[+CSR] writes directly into out_add!
                                enum ggml_status st = is_qtip
                                    ? dispatch_qtip_locked(state, node, csr_n, out_add)
                                    : dispatch_bitcos_locked(state, node, csr_n, out_add);
                                if (st != GGML_STATUS_SUCCESS) { ensure_idle_locked(state); return st; }

                                // 2) SUPER_EXPERT_ROUTE(mode=0) computes se_slot (no barrier needed against BITCOS/QTIP!)
                                const struct ggml_tensor * sr_ids = se_slot->src[0];
                                const uint32_t sr_n_used = static_cast<uint32_t>(sr_ids->ne[0]);
                                const uint32_t sr_n_tok  = static_cast<uint32_t>(sr_ids->ne[1]);
                                ggml_kiln::ka_super_expert_route_t srk = {};
                                srk.ids_va   = va_ids;
                                srk.se_va    = va_seids;
                                srk.dst_va   = va_seslot;
                                srk.n_used   = sr_n_used;
                                srk.n_se     = static_cast<uint32_t>(se_slot->src[1]->ne[0]);
                                srk.ids_nb0  = static_cast<uint32_t>(sr_ids->nb[0]);
                                srk.ids_nb1  = static_cast<uint32_t>(sr_ids->nb[1]);
                                srk.dst_nb_s = static_cast<uint32_t>(se_slot->nb[0]);
                                srk.dst_nb_t = static_cast<uint32_t>(se_slot->nb[1]);
                                srk.mode     = 0u;
                                kiln_gpu_buffer * srbufs[3] = { bo_ids, bo_seids, bo_seslot };
                                int rc = launch_async_locked(state, state->kernels.super_expert_route,
                                                             64u, div_ceil_u32(sr_n_used, 64u), sr_n_tok,
                                                             &srk, srbufs, 3u, 0);
                                if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                for (int ps = 0; ps < 4; ++ps) {
                                    if (state->moe_plan[ps].ids_va == va_seslot) state->moe_plan[ps].ids_va = 0;
                                }

                                // 3) MUL_MAT_ID with skip_zero (n_x |= 0x80000000u) overwrites ONLY SE slots in out_add!
                                const uint32_t N      = static_cast<uint32_t>(out_add->ne[0]);
                                const uint32_t n_used = static_cast<uint32_t>(out_add->ne[1]);
                                const uint32_t n_tok  = static_cast<uint32_t>(out_add->ne[2]);
                                uint32_t se_K = static_cast<uint32_t>(se_w->ne[0]);
                                if (se_w->type == GGML_TYPE_Q4_K || se_w->type == GGML_TYPE_Q6_K) se_K /= 256u;
                                else if (se_w->type == GGML_TYPE_PQ4_1) se_K /= 128u;
                                else if (se_w->type == GGML_TYPE_Q8_0) se_K /= 32u;
                                ggml_kiln::ka_mul_mat_id_t mka = {};
                                mka.src0_va  = va_sew;
                                mka.src1_va  = va_x;
                                mka.ids_va   = va_seslot;
                                mka.dst_va   = va_out;
                                mka.K        = se_K;
                                mka.N        = N;
                                mka.n_expert = static_cast<uint32_t>(se_w->ne[2]);
                                mka.n_x      = static_cast<uint32_t>(x_t->ne[1]) | 0x80000000u; // skip_zero!
                                mka.nb01     = static_cast<uint32_t>(se_w->nb[1]);
                                mka.nb02     = static_cast<uint32_t>(se_w->nb[2]);
                                mka.nb11     = static_cast<uint32_t>(x_t->nb[1]);
                                mka.nb12     = static_cast<uint32_t>(x_t->nb[2]);
                                mka.ids_nb0  = static_cast<uint32_t>(se_slot->nb[0]);
                                mka.ids_nb1  = static_cast<uint32_t>(se_slot->nb[1]);
                                mka.dst_nb1  = static_cast<uint32_t>(out_add->nb[1]);
                                mka.dst_nb2  = static_cast<uint32_t>(out_add->nb[2]);
                                kiln_gpu_buffer * mbufs[5] = { bo_sew, bo_x, bo_seslot, bo_out, nullptr };
                                static const bool disable_wmma_id = (std::getenv("GGML_KILN_DISABLE_WMMA") != nullptr);
                                if (se_is_16b) {
                                    if (!disable_wmma_id && n_tok >= 8u && mka.n_expert <= 1024u && n_used <= 256u) {
                                        uint64_t tva = 0;
                                        kiln_gpu_buffer * tbo = nullptr;
                                        uint32_t max_tasks = 0;
                                        state->cur_barrier = 1;
                                        if (ensure_moe_plan_locked(state, va_seslot, bo_seslot, mka.ids_nb0, mka.ids_nb1,
                                                                   n_used, n_tok, mka.n_expert, tva, tbo, max_tasks, 32u, true)) {
                                            mka.ids_va = tva;
                                            mbufs[4]   = tbo;
                                            const int wk = (se_w->type == GGML_TYPE_BF16)
                                                         ? state->kernels.mul_mat_id_wmma_bf16
                                                         : state->kernels.mul_mat_id_wmma_f16;
                                            rc = launch_async_locked(state, wk, 128u, div_ceil_u32(N, 64u), 1u,
                                                                     &mka, mbufs, 5u, 2, max_tasks);
                                        } else {
                                            const int dk = (se_w->type == GGML_TYPE_BF16)
                                                         ? state->kernels.mul_mat_id_w32_r4_bf16
                                                         : state->kernels.mul_mat_id_w32_r4_f16;
                                            rc = launch_async_locked(state, dk, 32u, div_ceil_u32(N, 4u), n_used,
                                                                     &mka, mbufs, 4u, 2, n_tok);
                                        }
                                    } else {
                                        const int dk = (se_w->type == GGML_TYPE_BF16)
                                                     ? state->kernels.mul_mat_id_w32_r4_bf16
                                                     : state->kernels.mul_mat_id_w32_r4_f16;
                                        rc = launch_async_locked(state, dk, 32u, div_ceil_u32(N, 4u), n_used,
                                                                 &mka, mbufs, 4u, 2, n_tok);
                                    }
                                } else {
                                    bool dispatched_q_wmma = false;
                                    if (!disable_wmma_id && n_tok >= 8u && mka.n_expert <= 1024u && n_used <= 256u &&
                                        (se_w->type == GGML_TYPE_Q4_K || se_w->type == GGML_TYPE_PQ4_1 || se_w->type == GGML_TYPE_Q8_0)) {
                                        uint64_t tva = 0;
                                        kiln_gpu_buffer * tbo = nullptr;
                                        uint32_t max_tasks = 0;
                                        state->cur_barrier = 1;
                                        if (ensure_moe_plan_locked(state, va_seslot, bo_seslot, mka.ids_nb0, mka.ids_nb1,
                                                                   n_used, n_tok, mka.n_expert, tva, tbo, max_tasks, 32u, true)) {
                                            mka.ids_va = tva;
                                            mka.K      = static_cast<uint32_t>(se_w->ne[0]);
                                            mbufs[4]   = tbo;
                                            if (se_w->type == GGML_TYPE_PQ4_1) {
                                                uint64_t fw_va = 0; kiln_gpu_buffer * fw_bo = nullptr; uint32_t fw_st = 0;
                                                if (ensure_fwht_f32_locked(state, va_x, bo_x, static_cast<uint32_t>(se_w->ne[0]),
                                                                           static_cast<uint32_t>(x_t->ne[1]) * n_tok, mka.nb11, fw_va, fw_bo, fw_st)) {
                                                    mka.src1_va = fw_va; mbufs[1] = fw_bo; mka.nb11 = fw_st; mka.nb12 = fw_st * static_cast<uint32_t>(x_t->ne[1]);
                                                }
                                            }
                                            const int wk = (se_w->type == GGML_TYPE_Q4_K)  ? state->kernels.mul_mat_id_wmma_q4_K_t32
                                                         : (se_w->type == GGML_TYPE_PQ4_1) ? state->kernels.mul_mat_id_wmma_pq4_1_t32
                                                                                           : state->kernels.mul_mat_id_wmma_q8_0_t32;
                                            rc = launch_async_locked(state, wk, 128u, div_ceil_u32(N, 64u), 1u,
                                                                     &mka, mbufs, 5u, 2, max_tasks);
                                            dispatched_q_wmma = true;
                                        }
                                    }
                                    if (!dispatched_q_wmma) {
                                        if (se_w->type == GGML_TYPE_PQ4_1) {
                                            uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                                            if (!ensure_q8_pq_locked(state, va_x, bo_x, static_cast<uint32_t>(se_w->ne[0]), static_cast<uint32_t>(x_t->ne[1]) * n_tok, mka.nb11, q8_va, q8_bo, q8_st)) {
                                                ensure_idle_locked(state); return GGML_STATUS_FAILED;
                                            }
                                            mka.src1_va = q8_va; mbufs[1] = q8_bo; mka.nb11 = q8_st; mka.nb12 = q8_st * static_cast<uint32_t>(x_t->ne[1]);
                                            rc = launch_async_locked(state, state->kernels.mul_mat_id_w32_pq4_1_q8_r2, 128u, div_ceil_u32(N, 8u), n_used, &mka, mbufs, 4u, 2, n_tok);
                                        } else {
                                        const int dk = (se_w->type == GGML_TYPE_Q4_K) ? state->kernels.mul_mat_id_vec4_q4_K :
                                                       (se_w->type == GGML_TYPE_Q6_K) ? state->kernels.mul_mat_id_vec4_q6_K :
                                                       state->kernels.mul_mat_id_vec4_q8_0;
                                        rc = launch_async_locked(state, dk, 128u, div_ceil_u32(N, 4u), n_used,
                                                                 &mka, mbufs, 4u, 2, n_tok);
                                        }
                                    }
                                }
                                if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }

                                if (profile_ops) {
                                    (void) kiln_gpu_flush(state->gpu);
                                    ensure_idle_locked(state);
                                    state->prof_op_ns[node->op] += static_cast<uint64_t>(
                                        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                                }
                                if (collect_stats || profile_ops) {
                                    state->prof_op_nodes[node->op]++;
                                    state->prof_op_launches[node->op] += (state->prof_launches - lb);
                                    state->prof_op_barriers[node->op] += (state->prof_barriers - bb);
                                }
                                if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                                for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                                for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                                if (sync_op && state->pending_async) ensure_idle_locked(state);
                                i = p_se + 6;
                                continue;
                            }
                        }
                    }
                }
            }

            // Pattern 19E (opt-in via GGML_KILN_MOE_GLU_FUSE=1; separate concurrent up+gate r2 is faster on GFX1151):
            static const bool enable_p19e_m5 = (std::getenv("GGML_KILN_MOE_GLU_FUSE") != nullptr);
            const bool p19e_bs1_ok = (node->ne[2] == 1 && use_q4_dot4_enabled() && (node->src[0] && (node->src[0]->ne[0] % 1024) == 0) && (node->ne[0] % 32) == 0);
            if ((p19e_bs1_ok || (enable_p19e_m5 && node->ne[2] >= 2 && node->ne[2] <= 5)) &&
                node->op == GGML_OP_MUL_MAT_ID && i + 22 < cgraph->n_nodes &&
                node->src[0] && ((node->src[0]->type == GGML_TYPE_Q4_K && (node->src[0]->ne[0] % 256) == 0) || (node->src[0]->type == GGML_TYPE_PQ4_1 && node->ne[2] == 1 && (node->src[0]->ne[0] % 1024) == 0)) &&
                node->ne[3] == 1) {
                struct p19_match_t {
                    int start_idx = -1;
                    int k_add     = -1;
                    int out_idx   = -1;
                    const ggml_tensor * w_q4k   = nullptr;
                    const ggml_tensor * x_t     = nullptr;
                    const ggml_tensor * ids_t   = nullptr;
                    const ggml_tensor * lb_bias = nullptr;
                    const ggml_tensor * se_w    = nullptr;
                    const ggml_tensor * se_ids  = nullptr;
                    const ggml_tensor * out_add = nullptr;
                };
                auto match_p19d_direct = [&](int start, p19_match_t & m) -> bool {
                    if (start + 10 >= cgraph->n_nodes) return false;
                    const ggml_tensor * n0 = cgraph->nodes[start];
                    const bool is_p19e_pq = (n0->src[0] && n0->src[0]->type == GGML_TYPE_PQ4_1 && n0->ne[2] == 1 && (n0->src[0]->ne[0] % 1024) == 0);
                    if (n0->op != GGML_OP_MUL_MAT_ID || !n0->src[0] ||
                        (!is_p19e_pq && (n0->src[0]->type != GGML_TYPE_Q4_K || (n0->src[0]->ne[0] % 256) != 0)) ||
                        n0->ne[2] < 1 || n0->ne[2] > 5 || n0->ne[3] != 1) {
                        return false;
                    }
                    int ka = -1;
                    if (start + 12 < cgraph->n_nodes &&
                        cgraph->nodes[start + 1]->op == GGML_OP_CONT &&
                        cgraph->nodes[start + 2]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[start + 3]->op == GGML_OP_GET_ROWS &&
                        cgraph->nodes[start + 4]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[start + 5]->op == GGML_OP_ADD) {
                        ka = start + 5;
                    } else if (start + 11 < cgraph->n_nodes &&
                               cgraph->nodes[start + 1]->op == GGML_OP_RESHAPE &&
                               cgraph->nodes[start + 2]->op == GGML_OP_GET_ROWS &&
                               cgraph->nodes[start + 3]->op == GGML_OP_RESHAPE &&
                               cgraph->nodes[start + 4]->op == GGML_OP_ADD) {
                        ka = start + 4;
                    } else if (cgraph->nodes[start + 1]->op == GGML_OP_GET_ROWS &&
                               cgraph->nodes[start + 2]->op == GGML_OP_RESHAPE &&
                               cgraph->nodes[start + 3]->op == GGML_OP_ADD) {
                        ka = start + 3;
                    }
                    if (ka < 0 || ka + 7 >= cgraph->n_nodes) return false;
                    if (cgraph->nodes[ka + 1]->op != GGML_OP_SUPER_EXPERT_ROUTE ||
                        cgraph->nodes[ka + 2]->op != GGML_OP_MUL_MAT_ID ||
                        cgraph->nodes[ka + 3]->op != GGML_OP_SUPER_EXPERT_ROUTE ||
                        cgraph->nodes[ka + 4]->op != GGML_OP_MUL ||
                        cgraph->nodes[ka + 5]->op != GGML_OP_SCALE ||
                        cgraph->nodes[ka + 6]->op != GGML_OP_MUL ||
                        cgraph->nodes[ka + 7]->op != GGML_OP_ADD) {
                        return false;
                    }
                    const ggml_tensor * w_q4k    = n0->src[0];
                    const ggml_tensor * x_t      = n0->src[1];
                    const ggml_tensor * ids_t    = n0->src[2];
                    const ggml_tensor * gr_bias  = cgraph->nodes[ka - 2];
                    const ggml_tensor * bias_3d  = cgraph->nodes[ka - 1];
                    const ggml_tensor * add_heal = cgraph->nodes[ka];
                    const ggml_tensor * se_slot  = cgraph->nodes[ka + 1];
                    const ggml_tensor * y_se     = cgraph->nodes[ka + 2];
                    const ggml_tensor * se_mask  = cgraph->nodes[ka + 3];
                    const ggml_tensor * m_se     = cgraph->nodes[ka + 4];
                    const ggml_tensor * inv_mask = cgraph->nodes[ka + 5];
                    const ggml_tensor * m_low    = cgraph->nodes[ka + 6];
                    const ggml_tensor * out_add  = cgraph->nodes[ka + 7];
                    const ggml_tensor * lb_bias  = gr_bias->src[0];
                    const ggml_tensor * se_w     = y_se->src[0];
                    bool ids_chain_ok = false;
                    if (ka == start + 5) {
                        ids_chain_ok = (cgraph->nodes[start + 1]->src[0] == ids_t &&
                                        cgraph->nodes[start + 2]->src[0] == cgraph->nodes[start + 1] &&
                                        gr_bias->src[1] == cgraph->nodes[start + 2]);
                    } else if (ka == start + 4) {
                        ids_chain_ok = (cgraph->nodes[start + 1]->src[0] == ids_t &&
                                        gr_bias->src[1] == cgraph->nodes[start + 1]);
                    } else {
                        const ggml_tensor * gr_i = gr_bias->src[1];
                        if (gr_i && gr_i->op == GGML_OP_RESHAPE) {
                            ids_chain_ok = (gr_i->src[0] == ids_t) ||
                                           (gr_i->src[0] && gr_i->src[0]->op == GGML_OP_CONT && gr_i->src[0]->src[0] == ids_t);
                        }
                    }
                    const int32_t m0 = ggml_get_op_params_i32(se_slot, 0);
                    const int32_t m1 = ggml_get_op_params_i32(se_mask, 0);
                    const float   sc = ggml_get_op_params_f32(inv_mask, 0);
                    const float   sb = ggml_get_op_params_f32(inv_mask, 1);
                    const bool direct_se = se_w && ((se_w->type == GGML_TYPE_Q8_0 && (se_w->ne[0] % 32) == 0) || (se_w->type == GGML_TYPE_Q4_K && n0->ne[2] == 1 && (se_w->ne[0] % 256) == 0) || (se_w->type == GGML_TYPE_PQ4_1 && n0->ne[2] == 1 && (se_w->ne[0] % 128) == 0)) &&
                                           se_slot->src[1] && se_slot->src[1]->ne[0] == se_w->ne[2] &&
                                           se_slot->src[1]->ne[0] <= 65535;
                    const bool bias_ok = lb_bias && (lb_bias->type == GGML_TYPE_F32 || lb_bias->type == GGML_TYPE_F16) &&
                                         lb_bias->ne[0] == out_add->ne[0] && lb_bias->ne[1] == w_q4k->ne[2] &&
                                         fits_u32_size(lb_bias->nb[1]);
                    if (!direct_se || !bias_ok || !x_t || !ids_t || !ids_chain_ok ||
                        x_t->type != GGML_TYPE_F32 || ids_t->type != GGML_TYPE_I32 ||
                        bias_3d->src[0] != gr_bias ||
                        !((add_heal->src[0] == n0 && add_heal->src[1] == bias_3d) ||
                          (add_heal->src[1] == n0 && add_heal->src[0] == bias_3d)) ||
                        m0 != 0 || m1 != 1 || sc != -1.0f || sb != 1.0f ||
                        se_slot->src[0] != ids_t || se_mask->src[0] != ids_t ||
                        se_mask->src[1] != se_slot->src[1] ||
                        y_se->src[1] != x_t || y_se->src[2] != se_slot ||
                        inv_mask->src[0] != se_mask ||
                        !((m_se->src[0] == y_se && m_se->src[1] == se_mask) || (m_se->src[1] == y_se && m_se->src[0] == se_mask)) ||
                        !((m_low->src[0] == add_heal && m_low->src[1] == inv_mask) || (m_low->src[1] == add_heal && m_low->src[0] == inv_mask)) ||
                        !((out_add->src[0] == m_se && out_add->src[1] == m_low) || (out_add->src[1] == m_se && out_add->src[0] == m_low)) ||
                        out_add->type != GGML_TYPE_F32 || !ggml_is_contiguous(out_add) ||
                        !ggml_are_same_shape(n0, out_add) || !ggml_are_same_shape(y_se, out_add) ||
                        out_add->ne[3] != 1) {
                        return false;
                    }
                    m.start_idx = start;
                    m.k_add     = ka;
                    m.out_idx   = ka + 7;
                    m.w_q4k     = w_q4k;
                    m.x_t       = x_t;
                    m.ids_t     = ids_t;
                    m.lb_bias   = lb_bias;
                    m.se_w      = se_w;
                    m.se_ids    = se_slot->src[1];
                    m.out_add   = out_add;
                    return true;
                };

                p19_match_t ma, mb;
                if (match_p19d_direct(i, ma) &&
                    match_p19d_direct(ma.out_idx + 1, mb) &&
                    mb.out_idx + 1 < cgraph->n_nodes &&
                    cgraph->nodes[mb.out_idx + 1]->op == GGML_OP_GLU) {
                    const int glu_idx = mb.out_idx + 1;
                    ggml_tensor * glu_node = cgraph->nodes[glu_idx];
                    const bool is_swiglu = (ggml_get_glu_op(glu_node) == GGML_GLU_OP_SWIGLU &&
                                            ggml_get_op_params_i32(glu_node, 1) == 0 &&
                                            glu_node->type == GGML_TYPE_F32 &&
                                            ggml_is_contiguous(glu_node));
                    const bool g_first = (glu_node->src[0] == ma.out_add && glu_node->src[1] == mb.out_add);
                    const bool u_first = (glu_node->src[0] == mb.out_add && glu_node->src[1] == ma.out_add);
                    const bool se_ids_eq = (ma.se_ids == mb.se_ids) ||
                        (ma.se_ids->type == GGML_TYPE_I32 && mb.se_ids->type == GGML_TYPE_I32 &&
                         ma.se_ids->ne[0] == mb.se_ids->ne[0] && ma.se_ids->op == GGML_OP_NONE && mb.se_ids->op == GGML_OP_NONE &&
                         ma.se_ids->data && mb.se_ids->data &&
                         std::memcmp(ma.se_ids->data, mb.se_ids->data, static_cast<size_t>(ma.se_ids->ne[0]) * sizeof(int32_t)) == 0);
                    if (is_swiglu && (g_first || u_first) &&
                        ma.x_t == mb.x_t && ma.ids_t == mb.ids_t && se_ids_eq &&
                        ma.w_q4k->ne[0] == mb.w_q4k->ne[0] && ma.w_q4k->ne[1] == mb.w_q4k->ne[1] &&
                        ma.w_q4k->ne[2] == mb.w_q4k->ne[2] &&
                        ma.w_q4k->nb[1] == mb.w_q4k->nb[1] && ma.w_q4k->nb[2] == mb.w_q4k->nb[2] &&
                        ma.lb_bias->type == mb.lb_bias->type && ma.lb_bias->nb[1] == mb.lb_bias->nb[1] &&
                        ma.se_w->nb[1] == mb.se_w->nb[1] && ma.se_w->nb[2] == mb.se_w->nb[2] &&
                        ggml_are_same_shape(ma.out_add, glu_node) &&
                        glu_node->data != ma.x_t->data && glu_node->data != ma.ids_t->data &&
                        glu_node->ne[1] <= 256 && ma.w_q4k->ne[2] <= 1024 &&
                        (static_cast<uint64_t>(ma.x_t->ne[1]) * ma.x_t->nb[1] + static_cast<uint64_t>(glu_node->ne[2]) * ma.x_t->nb[2] + static_cast<uint64_t>(ma.w_q4k->ne[0]) * 4ULL) <= 0x7fffffffULL &&
                        (static_cast<uint64_t>(glu_node->ne[1]) * glu_node->nb[1] + static_cast<uint64_t>(glu_node->ne[2]) * glu_node->nb[2]) <= 0x7fffffffULL) {
                        int idxs27[32];
                        ggml_op ops27[32];
                        int n_pat = 0;
                        for (int q = i; q <= glu_idx; ++q) {
                            if (ma.k_add == ma.start_idx + 4 && q == ma.start_idx + 1) continue;
                            if (mb.k_add == mb.start_idx + 4 && q == mb.start_idx + 1) continue;
                            idxs27[n_pat] = q;
                            ops27[n_pat]  = cgraph->nodes[q]->op;
                            ++n_pat;
                        }
                        if (ggml_can_fuse_subgraph_ext(cgraph, idxs27, n_pat, ops27, &glu_idx, 1)) {
                            const p19_match_t & mg = g_first ? ma : mb;
                            const p19_match_t & mu = g_first ? mb : ma;
                            uint64_t va_wg = 0, va_wu = 0, va_x = 0, va_ids = 0, va_out = 0;
                            uint64_t va_gb = 0, va_ub = 0, va_seids = 0, va_segw = 0, va_seuw = 0;
                            kiln_gpu_buffer *bo_wg=nullptr,*bo_wu=nullptr,*bo_x=nullptr,*bo_ids=nullptr,*bo_out=nullptr;
                            kiln_gpu_buffer *bo_gb=nullptr,*bo_ub=nullptr,*bo_seids=nullptr,*bo_segw=nullptr,*bo_seuw=nullptr;
                            if (resolve_tensor_va(mg.w_q4k, va_wg, bo_wg) &&
                                resolve_tensor_va(mu.w_q4k, va_wu, bo_wu) &&
                                resolve_tensor_va(mg.x_t, va_x, bo_x) &&
                                resolve_tensor_va(mg.ids_t, va_ids, bo_ids) &&
                                resolve_tensor_va(glu_node, va_out, bo_out) &&
                                resolve_tensor_va(mg.lb_bias, va_gb, bo_gb) &&
                                resolve_tensor_va(mu.lb_bias, va_ub, bo_ub) &&
                                resolve_tensor_va(mg.se_ids, va_seids, bo_seids) &&
                                resolve_tensor_va(mg.se_w, va_segw, bo_segw) &&
                                resolve_tensor_va(mu.se_w, va_seuw, bo_seuw)) {
                                kiln_va_range dsts[1], srcs[9];
                                int nd = 0, ns = 0;
                                if (resolve_tensor_va_range(glu_node, dsts[nd])) ++nd;
                                if (resolve_tensor_va_range(mg.w_q4k, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(mu.w_q4k, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(mg.x_t, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(mg.ids_t, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(mg.lb_bias, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(mu.lb_bias, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(mg.se_ids, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(mg.se_w, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(mu.se_w, srcs[ns])) ++ns;
                                bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                                state->cur_barrier = need_b ? 1 : 0;
                                state->cur_issued_barrier = false;
                                const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                                std::chrono::steady_clock::time_point t0;
                                if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                                const uint32_t N        = static_cast<uint32_t>(glu_node->ne[0]);
                                const uint32_t n_used   = static_cast<uint32_t>(glu_node->ne[1]);
                                const uint32_t n_tok    = static_cast<uint32_t>(glu_node->ne[2]);
                                const uint32_t n_expert = static_cast<uint32_t>(mg.w_q4k->ne[2]);
                                const uint32_t n_se     = static_cast<uint32_t>(mg.se_ids->ne[0]);

                                if (n_tok == 1u && use_q4_dot4_enabled() && (N % 32u) == 0u &&
                                    (mg.w_q4k->ne[0] % 1024) == 0 && mg.se_w->type == mu.se_w->type) {
                                    uint64_t q8_x_va = 0; kiln_gpu_buffer * q8_x_bo = nullptr; uint32_t q8_x_st = 0;
                                    uint64_t q8_o_va = 0; kiln_gpu_buffer * q8_o_bo = nullptr; uint32_t q8_o_st = 0;
                                    int q8_o_slot = -1;
                                    const bool p19e_is_pq4 = (mg.w_q4k->type == GGML_TYPE_PQ4_1);
                                    if ((p19e_is_pq4
                                        ? ensure_q8_pq_locked(state, va_x, bo_x, static_cast<uint32_t>(mg.w_q4k->ne[0]),
                                                              static_cast<uint32_t>(mg.x_t->ne[1]),
                                                              static_cast<uint32_t>(mg.x_t->nb[1]),
                                                              q8_x_va, q8_x_bo, q8_x_st)
                                        : ensure_q8_1_locked(state, va_x, bo_x, static_cast<uint32_t>(mg.w_q4k->ne[0]),
                                                             static_cast<uint32_t>(mg.x_t->ne[1]),
                                                             static_cast<uint32_t>(mg.x_t->nb[1]),
                                                             q8_x_va, q8_x_bo, q8_x_st)) &&
                                        alloc_q8_1_slot_locked(state, va_out, N, n_used,
                                                               static_cast<uint32_t>(glu_node->nb[1]),
                                                               q8_o_va, q8_o_bo, q8_o_st, q8_o_slot)) {
                                        ggml_kiln::ka_mul_mat_id_glu_q4k_bias_se_t gka = {};
                                        gka.gate_va    = va_wg;
                                        gka.up_va      = va_wu;
                                        gka.src1_va    = q8_x_va;
                                        gka.tasks_va   = va_ids;
                                        gka.dst_va     = va_out;
                                        gka.gbias_va   = va_gb;
                                        gka.ubias_va   = va_ub;
                                        gka.seids_va   = va_seids;
                                        gka.se_gate_va = va_segw;
                                        gka.se_up_va   = va_seuw;
                                        gka.K          = static_cast<uint32_t>(mg.w_q4k->ne[0] / (p19e_is_pq4 ? 128 : 256));
                                        gka.N          = N;
                                        gka.n_expert   = n_expert;
                                        gka.n_x        = static_cast<uint32_t>(mg.x_t->ne[1]);
                                        gka.nb01       = static_cast<uint32_t>(mg.w_q4k->nb[1]);
                                        gka.nb02       = static_cast<uint32_t>(mg.w_q4k->nb[2]);
                                        gka.nb11       = q8_x_st;
                                        gka.nb12       = static_cast<uint32_t>(mg.ids_t->nb[0]);
                                        gka.dst_nb1    = static_cast<uint32_t>(glu_node->nb[1]);
                                        gka.dst_nb2    = q8_o_st;
                                        gka.bias_nb1   = static_cast<uint32_t>(mg.lb_bias->nb[1]);
                                        gka.n_se_flags = (n_se & 0xffffu) |
                                                         (mg.lb_bias->type == GGML_TYPE_F16 ? 0x10000u : 0u) |
                                                         (mg.se_w->type == GGML_TYPE_Q4_K ? 0x80000u : 0u);
                                        gka.se_nb1     = static_cast<uint32_t>(mg.se_w->nb[1]);
                                        gka.se_nb2     = static_cast<uint32_t>(mg.se_w->nb[2]);
                                        gka.pad0       = static_cast<uint32_t>(q8_o_va & 0xffffffffULL);
                                        gka.pad1       = static_cast<uint32_t>(q8_o_va >> 32);
                                        kiln_gpu_buffer * gbufs[11] = { bo_wg, bo_wu, q8_x_bo, bo_ids, bo_out, bo_gb, bo_ub, bo_seids, bo_segw, bo_seuw, q8_o_bo };
                                        const int glu_se_kidx = p19e_is_pq4
                                            ? state->kernels.mul_mat_id_glu_w32_pq4_1_q8_bias_se_r2
                                            : state->kernels.mul_mat_id_glu_w32_q4_K_q8_bias_se_r2;
                                        int rc = launch_async_locked(state, glu_se_kidx,
                                                                     128u, div_ceil_u32(N, 4u), n_used,
                                                                     &gka, gbufs, 10u, 4, 1u);
                                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                        if (profile_ops) {
                                            (void) kiln_gpu_flush(state->gpu);
                                            ensure_idle_locked(state);
                                            state->prof_op_ns[GGML_OP_MUL_MAT_ID] += static_cast<uint64_t>(
                                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                                        }
                                        if (collect_stats || profile_ops) {
                                            state->prof_op_nodes[GGML_OP_MUL_MAT_ID]++;
                                            state->prof_op_launches[GGML_OP_MUL_MAT_ID] += (state->prof_launches - lb);
                                            state->prof_op_barriers[GGML_OP_MUL_MAT_ID] += (state->prof_barriers - bb);
                                        }
                                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                                        for (int di = 0; di < nd; ++di) record_dirty_range_locked(state, dsts[di]);
                                        for (int si = 0; si < ns; ++si) state->read_ranges.push_back(srcs[si]);
                                        // Register q8_out in q8_1_cache so ffn_down_exps hits cache with ZERO quantize!
                                        (void)q8_o_slot;
                                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                                        i = glu_idx;
                                        continue;
                                    }
                                }
                                uint64_t tva = 0;
                                kiln_gpu_buffer * tbo = nullptr;
                                uint32_t max_tasks = 0;
                                const uint64_t launches_before_plan = state->prof_launches;
                                if (ensure_moe_plan_locked(state, va_ids, bo_ids,
                                                           static_cast<uint32_t>(mg.ids_t->nb[0]),
                                                           static_cast<uint32_t>(mg.ids_t->nb[1]),
                                                           n_used, n_tok, n_expert,
                                                           tva, tbo, max_tasks, 8u, false)) {
                                    if (state->prof_launches != launches_before_plan) {
                                        state->cur_barrier = 1;
                                    }
                                    ggml_kiln::ka_mul_mat_id_glu_q4k_bias_se_t gka = {};
                                    gka.gate_va    = va_wg;
                                    gka.up_va      = va_wu;
                                    gka.src1_va    = va_x;
                                    gka.tasks_va   = tva;
                                    gka.dst_va     = va_out;
                                    gka.gbias_va   = va_gb;
                                    gka.ubias_va   = va_ub;
                                    gka.seids_va   = va_seids;
                                    gka.se_gate_va = va_segw;
                                    gka.se_up_va   = va_seuw;
                                    gka.K          = static_cast<uint32_t>(mg.w_q4k->ne[0] / 256);
                                    gka.N          = N;
                                    gka.n_expert   = n_expert;
                                    gka.n_x        = static_cast<uint32_t>(mg.x_t->ne[1]);
                                    gka.nb01       = static_cast<uint32_t>(mg.w_q4k->nb[1]);
                                    gka.nb02       = static_cast<uint32_t>(mg.w_q4k->nb[2]);
                                    gka.nb11       = static_cast<uint32_t>(mg.x_t->nb[1]);
                                    gka.nb12       = static_cast<uint32_t>(mg.x_t->nb[2]);
                                    gka.dst_nb1    = static_cast<uint32_t>(glu_node->nb[1]);
                                    gka.dst_nb2    = static_cast<uint32_t>(glu_node->nb[2]);
                                    gka.bias_nb1   = static_cast<uint32_t>(mg.lb_bias->nb[1]);
                                    gka.n_se_flags = (n_se & 0xffffu) | (mg.lb_bias->type == GGML_TYPE_F16 ? 0x10000u : 0u);
                                    gka.se_nb1     = static_cast<uint32_t>(mg.se_w->nb[1]);
                                    gka.se_nb2     = static_cast<uint32_t>(mg.se_w->nb[2]);
                                    kiln_gpu_buffer * gbufs[10] = { bo_wg, bo_wu, bo_x, tbo, bo_out, bo_gb, bo_ub, bo_seids, bo_segw, bo_seuw };
                                    int rc = launch_async_locked(state, state->kernels.mul_mat_id_glu_t8_q4_K_bias_se_m5,
                                                                 128u, div_ceil_u32(N, 4u), max_tasks,
                                                                 &gka, gbufs, 10u, 4, 1u);
                                    if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                    if (profile_ops) {
                                        (void) kiln_gpu_flush(state->gpu);
                                        ensure_idle_locked(state);
                                        state->prof_op_ns[GGML_OP_MUL_MAT_ID] += static_cast<uint64_t>(
                                            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                                    }
                                    if (collect_stats || profile_ops) {
                                        state->prof_op_nodes[GGML_OP_MUL_MAT_ID]++;
                                        state->prof_op_launches[GGML_OP_MUL_MAT_ID] += (state->prof_launches - lb);
                                        state->prof_op_barriers[GGML_OP_MUL_MAT_ID] += (state->prof_barriers - bb);
                                    }
                                    if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                                    for (int di = 0; di < nd; ++di) record_dirty_range_locked(state, dsts[di]);
                                    for (int si = 0; si < ns; ++si) state->read_ranges.push_back(srcs[si]);
                                    if (sync_op && state->pending_async) ensure_idle_locked(state);
                                    i = glu_idx;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // Pattern 19D (Qwen4 Model E healed Q4_K + SE4 decode fusion):
            //   MUL_MAT_ID(Q4_K) + [CONT+]RESHAPE(ids) + GET_ROWS(lb.bias) + RESHAPE + ADD +
            //   SUPER_EXPERT_ROUTE(0) + MUL_MAT_ID(SE) + SUPER_EXPERT_ROUTE(1) + MUL + SCALE(-1,+1) + MUL + ADD
            // Eliminates CONT, GET_ROWS, ADD, skips ALL overwritten SE slots in Q4_K, and launches Q4_K + SE concurrently!
            if (node->op == GGML_OP_MUL_MAT_ID && i + 10 < cgraph->n_nodes &&
                node->src[0] && ((node->src[0]->type == GGML_TYPE_Q4_K && (node->src[0]->ne[0] % 256) == 0) ||
                                 (node->src[0]->type == GGML_TYPE_PQ4_1 && node->ne[2] == 1 && node->src[0]->ne[0] == 512 && (node->ne[0] % 32) == 0)) &&
                node->ne[2] < 8 && node->ne[3] == 1) {
                int k_add = -1;
                if (i + 12 < cgraph->n_nodes &&
                    cgraph->nodes[i + 1]->op == GGML_OP_CONT &&
                    cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[i + 3]->op == GGML_OP_GET_ROWS &&
                    cgraph->nodes[i + 4]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[i + 5]->op == GGML_OP_ADD) {
                    k_add = i + 5;
                } else if (i + 11 < cgraph->n_nodes &&
                           cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                           cgraph->nodes[i + 2]->op == GGML_OP_GET_ROWS &&
                           cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE &&
                           cgraph->nodes[i + 4]->op == GGML_OP_ADD) {
                    k_add = i + 4;
                } else if (cgraph->nodes[i + 1]->op == GGML_OP_GET_ROWS &&
                           cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE &&
                           cgraph->nodes[i + 3]->op == GGML_OP_ADD) {
                    k_add = i + 3;
                }
                if (k_add >= 0 &&
                    cgraph->nodes[k_add + 1]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                    cgraph->nodes[k_add + 2]->op == GGML_OP_MUL_MAT_ID &&
                    cgraph->nodes[k_add + 3]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                    cgraph->nodes[k_add + 4]->op == GGML_OP_MUL &&
                    cgraph->nodes[k_add + 5]->op == GGML_OP_SCALE &&
                    cgraph->nodes[k_add + 6]->op == GGML_OP_MUL &&
                    cgraph->nodes[k_add + 7]->op == GGML_OP_ADD) {
                const int out_idx = k_add + 7;
                int idxs13[13];
                ggml_op ops13[13];
                int n_pat = 0;
                for (int q = i; q <= out_idx; ++q) {
                    // Skip RESHAPE(ids) view (external view_src=ids would fail ggml_can_fuse_subgraph_ext).
                    if (k_add == i + 4 && q == i + 1) continue;
                    idxs13[n_pat] = q;
                    ops13[n_pat]  = cgraph->nodes[q]->op;
                    ++n_pat;
                }
                if (ggml_can_fuse_subgraph_ext(cgraph, idxs13, n_pat, ops13, &out_idx, 1)) {
                    const ggml_tensor * w_q4k    = node->src[0];
                    const ggml_tensor * x_t      = node->src[1];
                    const ggml_tensor * ids_t    = node->src[2];
                    const ggml_tensor * gr_bias  = cgraph->nodes[k_add - 2];
                    const ggml_tensor * bias_3d  = cgraph->nodes[k_add - 1];
                    const ggml_tensor * add_heal = cgraph->nodes[k_add];
                    const ggml_tensor * se_slot  = cgraph->nodes[k_add + 1];
                    const ggml_tensor * y_se     = cgraph->nodes[k_add + 2];
                    const ggml_tensor * se_mask  = cgraph->nodes[k_add + 3];
                    const ggml_tensor * m_se     = cgraph->nodes[k_add + 4];
                    const ggml_tensor * inv_mask = cgraph->nodes[k_add + 5];
                    const ggml_tensor * m_low    = cgraph->nodes[k_add + 6];
                    ggml_tensor       * out_add  = cgraph->nodes[k_add + 7];
                    const ggml_tensor * lb_bias  = gr_bias->src[0];
                    const ggml_tensor * se_w     = y_se->src[0];
                    bool ids_chain_ok = false;
                    if (k_add == i + 5) {
                        ids_chain_ok = (cgraph->nodes[i + 1]->src[0] == ids_t &&
                                        cgraph->nodes[i + 2]->src[0] == cgraph->nodes[i + 1] &&
                                        gr_bias->src[1] == cgraph->nodes[i + 2]);
                    } else if (k_add == i + 4) {
                        ids_chain_ok = (cgraph->nodes[i + 1]->src[0] == ids_t &&
                                        gr_bias->src[1] == cgraph->nodes[i + 1]);
                    } else {
                        const ggml_tensor * gr_i = gr_bias->src[1];
                        if (gr_i && gr_i->op == GGML_OP_RESHAPE) {
                            ids_chain_ok = (gr_i->src[0] == ids_t) ||
                                           (gr_i->src[0] && gr_i->src[0]->op == GGML_OP_CONT && gr_i->src[0]->src[0] == ids_t);
                        }
                    }
                    const int32_t m0 = ggml_get_op_params_i32(se_slot, 0);
                    const int32_t m1 = ggml_get_op_params_i32(se_mask, 0);
                    const float   sc = ggml_get_op_params_f32(inv_mask, 0);
                    const float   sb = ggml_get_op_params_f32(inv_mask, 1);
                    const bool se_is_16b = se_w && (se_w->type == GGML_TYPE_BF16 || se_w->type == GGML_TYPE_F16) && ((se_w->ne[0] % 16) == 0);
                    const bool se_is_q   = se_w && (
                        (se_w->type == GGML_TYPE_Q4_K && (se_w->ne[0] % 256) == 0) ||
                        (se_w->type == GGML_TYPE_PQ4_1 && (se_w->ne[0] % 128) == 0) ||
                        (se_w->type == GGML_TYPE_Q6_K && (se_w->ne[0] % 256) == 0) ||
                        (se_w->type == GGML_TYPE_Q8_0 && (se_w->ne[0] % 32)  == 0));
                    const bool bias_ok = lb_bias && (lb_bias->type == GGML_TYPE_F32 || lb_bias->type == GGML_TYPE_F16) &&
                                         lb_bias->ne[0] == out_add->ne[0] && lb_bias->ne[1] == w_q4k->ne[2] &&
                                         fits_u32_size(lb_bias->nb[1]);
                    const bool ok =
                        (se_is_16b || se_is_q) && bias_ok && x_t && ids_t && ids_chain_ok &&
                        x_t->type == GGML_TYPE_F32 && ids_t->type == GGML_TYPE_I32 &&
                        bias_3d->src[0] == gr_bias &&
                        ((add_heal->src[0] == node && add_heal->src[1] == bias_3d) ||
                         (add_heal->src[1] == node && add_heal->src[0] == bias_3d)) &&
                        m0 == 0 && m1 == 1 && sc == -1.0f && sb == 1.0f &&
                        se_slot->src[0] == ids_t && se_mask->src[0] == ids_t &&
                        se_mask->src[1] == se_slot->src[1] &&
                        y_se->src[1] == x_t && y_se->src[2] == se_slot &&
                        inv_mask->src[0] == se_mask &&
                        ((m_se->src[0] == y_se && m_se->src[1] == se_mask) || (m_se->src[1] == y_se && m_se->src[0] == se_mask)) &&
                        ((m_low->src[0] == add_heal && m_low->src[1] == inv_mask) || (m_low->src[1] == add_heal && m_low->src[0] == inv_mask)) &&
                        ((out_add->src[0] == m_se && out_add->src[1] == m_low) || (out_add->src[1] == m_se && out_add->src[0] == m_low)) &&
                        out_add->type == GGML_TYPE_F32 && ggml_is_contiguous(out_add) &&
                        ggml_are_same_shape(node, out_add) && ggml_are_same_shape(y_se, out_add) &&
                        out_add->ne[3] == 1 &&
                        out_add->data != x_t->data && out_add->data != ids_t->data && out_add->data != se_slot->data &&
                        se_slot->src[1]->ne[0] <= 65535;
                    if (ok) {
                        const bool direct_se = ((se_w->type == GGML_TYPE_Q8_0 || ((se_w->type == GGML_TYPE_Q4_K || se_w->type == GGML_TYPE_PQ4_1) && out_add->ne[2] == 1 && use_q4_dot4_enabled())) && se_slot->src[1]->ne[0] == se_w->ne[2]);
                        uint64_t va_w = 0, va_x = 0, va_ids = 0, va_bias = 0, va_sew = 0, va_seids = 0, va_seslot = 0, va_out = 0;
                        kiln_gpu_buffer *bo_w=nullptr,*bo_x=nullptr,*bo_ids=nullptr,*bo_bias=nullptr;
                        kiln_gpu_buffer *bo_sew=nullptr,*bo_seids=nullptr,*bo_seslot=nullptr,*bo_out=nullptr;
                        if (resolve_tensor_va(w_q4k, va_w, bo_w) &&
                            resolve_tensor_va(x_t, va_x, bo_x) &&
                            resolve_tensor_va(ids_t, va_ids, bo_ids) &&
                            resolve_tensor_va(lb_bias, va_bias, bo_bias) &&
                            resolve_tensor_va(se_w, va_sew, bo_sew) &&
                            resolve_tensor_va(se_slot->src[1], va_seids, bo_seids) &&
                            (direct_se || resolve_tensor_va(se_slot, va_seslot, bo_seslot)) &&
                            resolve_tensor_va(out_add, va_out, bo_out)) {
                            kiln_va_range dsts[2], srcs[6];
                            int nd = 0, ns = 0;
                            if (resolve_tensor_va_range(out_add, dsts[nd])) ++nd;
                            if (!direct_se && resolve_tensor_va_range(se_slot, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(w_q4k, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(x_t, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(ids_t, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(lb_bias, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(se_w, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(se_slot->src[1], srcs[ns])) ++ns;
                            bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                            state->cur_barrier = need_b ? 1 : 0;
                            state->cur_issued_barrier = false;
                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                            std::chrono::steady_clock::time_point t0;
                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                            const uint32_t N      = static_cast<uint32_t>(out_add->ne[0]);
                            const uint32_t n_used = static_cast<uint32_t>(out_add->ne[1]);
                            const uint32_t n_tok  = static_cast<uint32_t>(out_add->ne[2]);
                            const uint32_t n_se   = static_cast<uint32_t>(se_slot->src[1]->ne[0]);
                            int rc = 0;

                            if (!direct_se) {
                                // 1) SUPER_EXPERT_ROUTE(mode=0) computes se_slot[slot, tok]
                                ggml_kiln::ka_super_expert_route_t srk = {};
                                srk.ids_va   = va_ids;
                                srk.se_va    = va_seids;
                                srk.dst_va   = va_seslot;
                                srk.n_used   = static_cast<uint32_t>(ids_t->ne[0]);
                                srk.n_se     = n_se;
                                srk.ids_nb0  = static_cast<uint32_t>(ids_t->nb[0]);
                                srk.ids_nb1  = static_cast<uint32_t>(ids_t->nb[1]);
                                srk.dst_nb_s = static_cast<uint32_t>(se_slot->nb[0]);
                                srk.dst_nb_t = static_cast<uint32_t>(se_slot->nb[1]);
                                srk.mode     = 0u;
                                kiln_gpu_buffer * srbufs[3] = { bo_ids, bo_seids, bo_seslot };
                                rc = launch_async_locked(state, state->kernels.super_expert_route,
                                                         64u, div_ceil_u32(srk.n_used, 64u), static_cast<uint32_t>(ids_t->ne[1]),
                                                         &srk, srbufs, 3u, 1);
                                if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                            }

                            // 2) Fused Q4_K + lb.bias (skips ALL SE slots -> zero wasted Q4_K DRAM reads!)
                            ggml_kiln::ka_mul_mat_id_q4k_bias_se_t qka = {};
                            qka.src0_va    = va_w;
                            qka.src1_va    = va_x;
                            qka.ids_va     = va_ids;
                            qka.dst_va     = va_out;
                            qka.K          = static_cast<uint32_t>(w_q4k->ne[0] / (w_q4k->type == GGML_TYPE_PQ4_1 ? 128 : 256));
                            qka.N          = N;
                            qka.n_expert   = static_cast<uint32_t>(w_q4k->ne[2]);
                            qka.n_x        = static_cast<uint32_t>(x_t->ne[1]);
                            qka.nb01       = static_cast<uint32_t>(w_q4k->nb[1]);
                            qka.nb02       = static_cast<uint32_t>(w_q4k->nb[2]);
                            qka.nb11       = static_cast<uint32_t>(x_t->nb[1]);
                            qka.nb12       = static_cast<uint32_t>(x_t->nb[2]);
                            qka.ids_nb0    = static_cast<uint32_t>(ids_t->nb[0]);
                            qka.ids_nb1    = static_cast<uint32_t>(ids_t->nb[1]);
                            qka.dst_nb1    = static_cast<uint32_t>(out_add->nb[1]);
                            qka.dst_nb2    = static_cast<uint32_t>(out_add->nb[2]);
                            qka.bias_va    = va_bias;
                            qka.seslot_va  = direct_se ? va_seids : va_seslot;
                            qka.bias_nb1   = static_cast<uint32_t>(lb_bias->nb[1]);
                            qka.seslot_nb0 = static_cast<uint32_t>(se_slot->nb[0]);
                            qka.seslot_nb1 = static_cast<uint32_t>(se_slot->nb[1]);
                            qka.n_se_flags = (n_se & 0xffffu) | (lb_bias->type == GGML_TYPE_F16 ? 0x10000u : 0u) | (direct_se ? 0x60000u : 0u) | (se_w->type == GGML_TYPE_Q4_K ? 0x80000u : 0u);
                            qka.se_w_va    = direct_se ? va_sew : 0;
                            qka.se_nb1     = direct_se ? static_cast<uint32_t>(se_w->nb[1]) : 0u;
                            qka.se_nb2     = direct_se ? static_cast<uint32_t>(se_w->nb[2]) : 0u;
                            kiln_gpu_buffer * qbufs[7] = { bo_w, bo_x, bo_ids, bo_out, bo_bias, direct_se ? bo_seids : bo_seslot, direct_se ? bo_sew : nullptr };
                            const bool use_t8 = direct_se && n_tok >= 2u && n_tok <= 8u &&
                                                n_used <= 256u && w_q4k->ne[2] <= 1024 &&
                                                (static_cast<uint64_t>(x_t->ne[1]) * x_t->nb[1] + static_cast<uint64_t>(n_tok) * x_t->nb[2] + static_cast<uint64_t>(w_q4k->ne[0]) * 4ULL) <= 0x7fffffffULL &&
                                                (static_cast<uint64_t>(n_used) * out_add->nb[1] + static_cast<uint64_t>(n_tok) * out_add->nb[2]) <= 0x7fffffffULL;
                            bool ran_t8 = false;
                            if (use_t8) {
                                uint64_t tva = 0;
                                kiln_gpu_buffer * tbo = nullptr;
                                uint32_t max_tasks = 0;
                                const uint64_t launches_before_plan = state->prof_launches;
                                if (ensure_moe_plan_locked(state, va_ids, bo_ids,
                                                           qka.ids_nb0, qka.ids_nb1,
                                                           n_used, n_tok, qka.n_expert,
                                                           tva, tbo, max_tasks, 8u, false)) {
                                    if (state->prof_launches != launches_before_plan) {
                                        state->cur_barrier = 1;
                                    }
                                    qka.ids_va = tva;
                                    qbufs[2]   = tbo;
                                    static const char * moe_r4_env = std::getenv("GGML_KILN_MOE_R4");
                                    const bool use_t8_r4 = (n_tok <= 4u) &&
                                                           (!moe_r4_env ||
                                                            (std::strcmp(moe_r4_env, "0") != 0 &&
                                                             (std::strcmp(moe_r4_env, "down") != 0 || N >= 1024u)));
                                    const bool use_t8_r2 = (!use_t8_r4 && n_tok <= 5u);
                                    const int tkidx = use_t8_r4 ? state->kernels.mul_mat_id_t8_q4_K_bias_se_r4_m4
                                                    : (use_t8_r2 ? state->kernels.mul_mat_id_t8_q4_K_bias_se_r2_m5
                                                                 : state->kernels.mul_mat_id_t8_q4_K_bias_se);
                                    const uint32_t rpw = use_t8_r4 ? 16u : (use_t8_r2 ? 8u : 4u);
                                    rc = launch_async_locked(state, tkidx,
                                                             128u, div_ceil_u32(N, rpw), max_tasks,
                                                             &qka, qbufs, 7u, 4, 1u);
                                    ran_t8 = true;
                                }
                            }
                            if (!ran_t8) {
                                const bool use_r2 = direct_se;
                                int id_kidx = use_r2 ? state->kernels.mul_mat_id_w32_q4_K_bias_se_r2
                                                     : state->kernels.mul_mat_id_w32_q4_K_bias_se;
                                if (use_r2 && use_q4_dot4_enabled() && n_tok == 1u) {
                                    if (w_q4k->type == GGML_TYPE_PQ4_1 && qka.K == 4u && (N % 32u) == 0u && se_w->type == GGML_TYPE_PQ4_1) {
                                        id_kidx = state->kernels.mul_mat_id_w32_pq4_1_k512_r8_lds;
                                    } else if (qka.K == 2u && (N % 32u) == 0u && se_w->type == GGML_TYPE_Q4_K &&
                                        state->kernels.mul_mat_id_w32_q4_K_k512_r8_lds >= 0) {
                                        id_kidx = state->kernels.mul_mat_id_w32_q4_K_k512_r8_lds;
                                    } else {
                                        const uint32_t nx_rows = static_cast<uint32_t>(x_t->ne[1]);
                                        const uint32_t x_K     = static_cast<uint32_t>(x_t->ne[0]);
                                        uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                                        if (ensure_q8_1_locked(state, va_x, bo_x, x_K, nx_rows,
                                                               static_cast<uint32_t>(x_t->nb[1]), q8_va, q8_bo, q8_st)) {
                                            qka.src1_va = q8_va;
                                            qka.nb11    = q8_st;
                                            qka.nb12    = q8_st * nx_rows;
                                            qbufs[1]    = q8_bo;
                                            if (qka.K == 2u && (N % 16u) == 0u && se_w->type == GGML_TYPE_Q4_K) {
                                                id_kidx = state->kernels.mul_mat_id_w32_q4_K_q8_k512_r4;
                                            } else {
                                                id_kidx = state->kernels.mul_mat_id_w32_q4_K_q8_bias_se_r2;
                                            }
                                        }
                                    }
                                }
                                const uint32_t id_rpw = (id_kidx == state->kernels.mul_mat_id_w32_q4_K_k512_r8_lds || id_kidx == state->kernels.mul_mat_id_w32_pq4_1_k512_r8_lds) ? 32u
                                                      : (id_kidx == state->kernels.mul_mat_id_w32_q4_K_q8_k512_r4) ? 16u
                                                      : (use_r2 ? 8u : 16u);
                                rc = launch_async_locked(state,
                                                         id_kidx,
                                                         128u, div_ceil_u32(N, id_rpw), n_used,
                                                         &qka, qbufs, direct_se ? 7u : 6u, direct_se ? 4 : 2, n_tok);
                            }
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }

                            // 3) Non-direct SE fallback (BF16/F16/Q6_K SE): runs concurrently on disjoint slots
                            if (!direct_se) {
                                uint32_t se_K = static_cast<uint32_t>(se_w->ne[0]);
                                if (se_w->type == GGML_TYPE_Q4_K || se_w->type == GGML_TYPE_Q6_K) se_K /= 256u;
                                else if (se_w->type == GGML_TYPE_PQ4_1) se_K /= 128u;
                                else if (se_w->type == GGML_TYPE_Q8_0) se_K /= 32u;
                                ggml_kiln::ka_mul_mat_id_t mka = {};
                                mka.src0_va  = va_sew;
                                mka.src1_va  = va_x;
                                mka.ids_va   = va_seslot;
                                mka.dst_va   = va_out;
                                mka.K        = se_K;
                                mka.N        = N;
                                mka.n_expert = static_cast<uint32_t>(se_w->ne[2]);
                                mka.n_x      = static_cast<uint32_t>(x_t->ne[1]) | 0x80000000u;
                                mka.nb01     = static_cast<uint32_t>(se_w->nb[1]);
                                mka.nb02     = static_cast<uint32_t>(se_w->nb[2]);
                                mka.nb11     = static_cast<uint32_t>(x_t->nb[1]);
                                mka.nb12     = static_cast<uint32_t>(x_t->nb[2]);
                                mka.ids_nb0  = static_cast<uint32_t>(se_slot->nb[0]);
                                mka.ids_nb1  = static_cast<uint32_t>(se_slot->nb[1]);
                                mka.dst_nb1  = static_cast<uint32_t>(out_add->nb[1]);
                                mka.dst_nb2  = static_cast<uint32_t>(out_add->nb[2]);
                                kiln_gpu_buffer * mbufs[4] = { bo_sew, bo_x, bo_seslot, bo_out };
                                if (se_is_16b) {
                                    const int dk = (se_w->type == GGML_TYPE_BF16)
                                                 ? state->kernels.mul_mat_id_w32_r4_bf16
                                                 : state->kernels.mul_mat_id_w32_r4_f16;
                                    rc = launch_async_locked(state, dk, 32u, div_ceil_u32(N, 4u), n_used,
                                                             &mka, mbufs, 4u, 0, n_tok);
                                } else {
                                    const int dk = (se_w->type == GGML_TYPE_Q4_K) ? state->kernels.mul_mat_id_vec4_q4_K :
                                                   (se_w->type == GGML_TYPE_Q6_K) ? state->kernels.mul_mat_id_vec4_q6_K :
                                                   state->kernels.mul_mat_id_vec4_q8_0;
                                    rc = launch_async_locked(state, dk, 128u, div_ceil_u32(N, 4u), n_used,
                                                             &mka, mbufs, 4u, 0, n_tok);
                                }
                            }
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }

                            if (profile_ops) {
                                (void) kiln_gpu_flush(state->gpu);
                                ensure_idle_locked(state);
                                state->prof_op_ns[GGML_OP_MUL_MAT_ID] += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                            }
                            if (collect_stats || profile_ops) {
                                state->prof_op_nodes[GGML_OP_MUL_MAT_ID]++;
                                state->prof_op_launches[GGML_OP_MUL_MAT_ID] += (state->prof_launches - lb);
                                state->prof_op_barriers[GGML_OP_MUL_MAT_ID] += (state->prof_barriers - bb);
                            }
                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                            for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                            for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                            i = out_idx;
                            continue;
                        }
                    }
                }
                }
            }

            // Pattern 19C-bias: [CONT+]RESHAPE(ids) + GET_ROWS(lb.bias) + RESHAPE + ADD(y_a, bias) + SE_7_OPS
            // Eliminates CONT + GET_ROWS + bin_2d_f32 (120x/pass on Qwen4 Q4_K & FLUTE4 prefill/decode) via vectorized add_id_f32!
            if ((node->op == GGML_OP_CONT || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_GET_ROWS)) {
                int k_add = -1;
                if (node->op == GGML_OP_CONT && i + 11 < cgraph->n_nodes &&
                    cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[i + 2]->op == GGML_OP_GET_ROWS &&
                    cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[i + 4]->op == GGML_OP_ADD) {
                    k_add = i + 4;
                } else if (node->op == GGML_OP_RESHAPE && i + 10 < cgraph->n_nodes &&
                           cgraph->nodes[i + 1]->op == GGML_OP_GET_ROWS &&
                           cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE &&
                           cgraph->nodes[i + 3]->op == GGML_OP_ADD) {
                    k_add = i + 3;
                } else if (node->op == GGML_OP_GET_ROWS && i + 9 < cgraph->n_nodes &&
                           cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                           cgraph->nodes[i + 2]->op == GGML_OP_ADD) {
                    k_add = i + 2;
                }
                if (k_add >= 0 &&
                    cgraph->nodes[k_add + 1]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                    cgraph->nodes[k_add + 2]->op == GGML_OP_MUL_MAT_ID &&
                    cgraph->nodes[k_add + 3]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                    cgraph->nodes[k_add + 4]->op == GGML_OP_MUL &&
                    cgraph->nodes[k_add + 5]->op == GGML_OP_SCALE &&
                    cgraph->nodes[k_add + 6]->op == GGML_OP_MUL &&
                    cgraph->nodes[k_add + 7]->op == GGML_OP_ADD) {
                    const int k_end = k_add + 7;
                    const int n_pat = k_end - i + 1;
                    int idxs_b[12];
                    ggml_op ops_b[12];
                    for (int q = 0; q < n_pat; ++q) {
                        idxs_b[q] = i + q;
                        ops_b[q]  = cgraph->nodes[i + q]->op;
                    }
                    if (ggml_can_fuse_subgraph_ext(cgraph, idxs_b, n_pat, ops_b, &k_end, 1)) {
                        const ggml_tensor * gr_bias  = cgraph->nodes[k_add - 2];
                        const ggml_tensor * bias_3d  = cgraph->nodes[k_add - 1];
                        const ggml_tensor * add_heal = cgraph->nodes[k_add];
                        const ggml_tensor * se_slot  = cgraph->nodes[k_add + 1];
                        const ggml_tensor * y_se     = cgraph->nodes[k_add + 2];
                        const ggml_tensor * se_mask  = cgraph->nodes[k_add + 3];
                        const ggml_tensor * m_se     = cgraph->nodes[k_add + 4];
                        const ggml_tensor * inv_mask = cgraph->nodes[k_add + 5];
                        const ggml_tensor * m_low    = cgraph->nodes[k_add + 6];
                        ggml_tensor       * out_add  = cgraph->nodes[k_add + 7];
                        const ggml_tensor * lb_bias  = gr_bias->src[0];
                        const ggml_tensor * ids_t    = se_slot->src[0];
                        const ggml_tensor * se_w     = y_se->src[0];
                        const ggml_tensor * x_t      = y_se->src[1];
                        const ggml_tensor * y_a      = (add_heal->src[0] == bias_3d) ? add_heal->src[1]
                                                     : (add_heal->src[1] == bias_3d ? add_heal->src[0] : nullptr);
                        bool ids_chain_ok = false;
                        if (node->op == GGML_OP_CONT) {
                            ids_chain_ok = (node->src[0] == ids_t && cgraph->nodes[i + 1]->src[0] == node && gr_bias->src[1] == cgraph->nodes[i + 1]);
                        } else if (node->op == GGML_OP_RESHAPE) {
                            ids_chain_ok = (node->src[0] == ids_t && gr_bias->src[1] == node);
                        } else {
                            const ggml_tensor * gr_i = gr_bias->src[1];
                            if (gr_i && gr_i->op == GGML_OP_RESHAPE) {
                                ids_chain_ok = (gr_i->src[0] == ids_t) ||
                                               (gr_i->src[0] && gr_i->src[0]->op == GGML_OP_CONT && gr_i->src[0]->src[0] == ids_t);
                            }
                        }
                        const int32_t m0 = ggml_get_op_params_i32(se_slot, 0);
                        const int32_t m1 = ggml_get_op_params_i32(se_mask, 0);
                        const float   sc = ggml_get_op_params_f32(inv_mask, 0);
                        const float   sb = ggml_get_op_params_f32(inv_mask, 1);
                        const bool se_is_16b = se_w && (se_w->type == GGML_TYPE_BF16 || se_w->type == GGML_TYPE_F16) && ((se_w->ne[0] % 16) == 0);
                        const bool se_is_q   = se_w && (
                            (se_w->type == GGML_TYPE_Q4_K && (se_w->ne[0] % 256) == 0) ||
                        (se_w->type == GGML_TYPE_PQ4_1 && (se_w->ne[0] % 128) == 0) ||
                            (se_w->type == GGML_TYPE_PQ4_1 && (se_w->ne[0] % 128) == 0) ||
                            (se_w->type == GGML_TYPE_Q6_K && (se_w->ne[0] % 256) == 0) ||
                            (se_w->type == GGML_TYPE_Q8_0 && (se_w->ne[0] % 32)  == 0));
                        const bool ok =
                            ids_chain_ok && y_a && lb_bias && ids_t && x_t && (se_is_16b || se_is_q) &&
                            bias_3d->src[0] == gr_bias &&
                            y_a->type == GGML_TYPE_F32 && lb_bias->type == GGML_TYPE_F32 &&
                            ids_t->type == GGML_TYPE_I32 && out_add->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(lb_bias) && ggml_is_contiguous(out_add) &&
                            y_a->nb[0] == sizeof(float) &&
                            ggml_are_same_shape(y_a, out_add) && ggml_are_same_shape(y_se, out_add) &&
                            lb_bias->ne[0] == out_add->ne[0] && out_add->ne[3] == 1 &&
                            fits_u32_size(y_a->nb[1]) && fits_u32_size(y_a->nb[2]) &&
                            fits_u32_size(lb_bias->nb[1]) &&
                            fits_u32_size(ids_t->nb[0]) && fits_u32_size(ids_t->nb[1]) &&
                            fits_u32_size(out_add->nb[1]) && fits_u32_size(out_add->nb[2]) &&
                            m0 == 0 && m1 == 1 && sc == -1.0f && sb == 1.0f &&
                            se_mask->src[0] == ids_t && se_mask->src[1] == se_slot->src[1] &&
                            y_se->src[2] == se_slot && inv_mask->src[0] == se_mask &&
                            ((m_se->src[0] == y_se && m_se->src[1] == se_mask) || (m_se->src[1] == y_se && m_se->src[0] == se_mask)) &&
                            ((m_low->src[0] == add_heal && m_low->src[1] == inv_mask) || (m_low->src[1] == add_heal && m_low->src[0] == inv_mask)) &&
                            ((out_add->src[0] == m_se && out_add->src[1] == m_low) || (out_add->src[1] == m_se && out_add->src[0] == m_low)) &&
                            out_add->data != x_t->data && out_add->data != ids_t->data && out_add->data != se_slot->data;
                        if (ok) {
                            uint64_t va_a = 0, va_b = 0, va_sew = 0, va_x = 0, va_ids = 0, va_seids = 0, va_seslot = 0, va_out = 0;
                            kiln_gpu_buffer *bo_a=nullptr,*bo_b=nullptr,*bo_sew=nullptr,*bo_x=nullptr,*bo_ids=nullptr,*bo_seids=nullptr,*bo_seslot=nullptr,*bo_out=nullptr;
                            if (resolve_tensor_va(y_a, va_a, bo_a) &&
                                resolve_tensor_va(lb_bias, va_b, bo_b) &&
                                resolve_tensor_va(se_w, va_sew, bo_sew) &&
                                resolve_tensor_va(x_t, va_x, bo_x) &&
                                resolve_tensor_va(ids_t, va_ids, bo_ids) &&
                                resolve_tensor_va(se_slot->src[1], va_seids, bo_seids) &&
                                resolve_tensor_va(se_slot, va_seslot, bo_seslot) &&
                                resolve_tensor_va(out_add, va_out, bo_out)) {
                                kiln_va_range dsts[2], srcs[6];
                                int nd = 0, ns = 0;
                                if (resolve_tensor_va_range(out_add, dsts[nd])) ++nd;
                                if (resolve_tensor_va_range(se_slot, dsts[nd])) ++nd;
                                if (resolve_tensor_va_range(y_a, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(lb_bias, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(se_w, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(x_t, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(ids_t, srcs[ns])) ++ns;
                                if (resolve_tensor_va_range(se_slot->src[1], srcs[ns])) ++ns;
                                bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                                state->cur_barrier = need_b ? 1 : 0;
                                state->cur_issued_barrier = false;
                                const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                                std::chrono::steady_clock::time_point t0;
                                if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                                const uint32_t N      = static_cast<uint32_t>(out_add->ne[0]);
                                const uint32_t n_used = static_cast<uint32_t>(out_add->ne[1]);
                                const uint32_t n_tok  = static_cast<uint32_t>(out_add->ne[2]);

                                // 1) Vectorized add_id_f32: out_add = y_a + lb_bias[ids] directly (zero get_rows!)
                                ggml_kiln::ka_add_id_t aid = {};
                                aid.src0_va = va_a;
                                aid.src1_va = va_b;
                                aid.ids_va  = va_ids;
                                aid.dst_va  = va_out;
                                aid.ne0     = N;
                                aid.nb01    = static_cast<uint32_t>(y_a->nb[1]);
                                aid.nb02    = static_cast<uint32_t>(y_a->nb[2]);
                                aid.nb11    = static_cast<uint32_t>(lb_bias->nb[1]);
                                aid.ids_nb0 = static_cast<uint32_t>(ids_t->nb[0]);
                                aid.ids_nb1 = static_cast<uint32_t>(ids_t->nb[1]);
                                aid.dst_nb1 = static_cast<uint32_t>(out_add->nb[1]);
                                aid.dst_nb2 = static_cast<uint32_t>(out_add->nb[2]);
                                kiln_gpu_buffer * abufs[4] = { bo_a, bo_b, bo_ids, bo_out };
                                int rc = launch_async_locked(state, state->kernels.add_id_f32,
                                                             64u, div_ceil_u32(N, 256u), n_used,
                                                             &aid, abufs, 4u, 1, n_tok);
                                if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }

                                // 2) SUPER_EXPERT_ROUTE(mode=0) computes se_slot concurrently!
                                ggml_kiln::ka_super_expert_route_t srk = {};
                                srk.ids_va   = va_ids;
                                srk.se_va    = va_seids;
                                srk.dst_va   = va_seslot;
                                srk.n_used   = static_cast<uint32_t>(ids_t->ne[0]);
                                srk.n_se     = static_cast<uint32_t>(se_slot->src[1]->ne[0]);
                                srk.ids_nb0  = static_cast<uint32_t>(ids_t->nb[0]);
                                srk.ids_nb1  = static_cast<uint32_t>(ids_t->nb[1]);
                                srk.dst_nb_s = static_cast<uint32_t>(se_slot->nb[0]);
                                srk.dst_nb_t = static_cast<uint32_t>(se_slot->nb[1]);
                                srk.mode     = 0u;
                                kiln_gpu_buffer * srbufs[3] = { bo_ids, bo_seids, bo_seslot };
                                rc = launch_async_locked(state, state->kernels.super_expert_route,
                                                         64u, div_ceil_u32(srk.n_used, 64u), static_cast<uint32_t>(ids_t->ne[1]),
                                                         &srk, srbufs, 3u, 0);
                                if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                for (int ps = 0; ps < 4; ++ps) {
                                    if (state->moe_plan[ps].ids_va == va_seslot) state->moe_plan[ps].ids_va = 0;
                                }

                                // 3) MUL_MAT_ID with skip_zero overwrites ONLY SE slots!
                                uint32_t se_K = static_cast<uint32_t>(se_w->ne[0]);
                                if (se_w->type == GGML_TYPE_Q4_K || se_w->type == GGML_TYPE_Q6_K) se_K /= 256u;
                                else if (se_w->type == GGML_TYPE_PQ4_1) se_K /= 128u;
                                else if (se_w->type == GGML_TYPE_Q8_0) se_K /= 32u;
                                ggml_kiln::ka_mul_mat_id_t mka = {};
                                mka.src0_va  = va_sew;
                                mka.src1_va  = va_x;
                                mka.ids_va   = va_seslot;
                                mka.dst_va   = va_out;
                                mka.K        = se_K;
                                mka.N        = N;
                                mka.n_expert = static_cast<uint32_t>(se_w->ne[2]);
                                mka.n_x      = static_cast<uint32_t>(x_t->ne[1]) | 0x80000000u;
                                mka.nb01     = static_cast<uint32_t>(se_w->nb[1]);
                                mka.nb02     = static_cast<uint32_t>(se_w->nb[2]);
                                mka.nb11     = static_cast<uint32_t>(x_t->nb[1]);
                                mka.nb12     = static_cast<uint32_t>(x_t->nb[2]);
                                mka.ids_nb0  = static_cast<uint32_t>(se_slot->nb[0]);
                                mka.ids_nb1  = static_cast<uint32_t>(se_slot->nb[1]);
                                mka.dst_nb1  = static_cast<uint32_t>(out_add->nb[1]);
                                mka.dst_nb2  = static_cast<uint32_t>(out_add->nb[2]);
                                kiln_gpu_buffer * mbufs[5] = { bo_sew, bo_x, bo_seslot, bo_out, nullptr };
                                static const bool disable_wmma_id = (std::getenv("GGML_KILN_DISABLE_WMMA") != nullptr);
                                bool dispatched_wmma = false;
                                if (!disable_wmma_id && n_tok >= 8u && mka.n_expert <= 1024u && n_used <= 256u &&
                                    (se_is_16b || se_w->type == GGML_TYPE_Q4_K || se_w->type == GGML_TYPE_PQ4_1 || se_w->type == GGML_TYPE_Q8_0)) {
                                    uint64_t tva = 0;
                                    kiln_gpu_buffer * tbo = nullptr;
                                    uint32_t max_tasks = 0;
                                    state->cur_barrier = 1;
                                    if (ensure_moe_plan_locked(state, va_seslot, bo_seslot, mka.ids_nb0, mka.ids_nb1,
                                                               n_used, n_tok, mka.n_expert, tva, tbo, max_tasks, 32u, true)) {
                                        mka.ids_va = tva;
                                        if (!se_is_16b) mka.K = static_cast<uint32_t>(se_w->ne[0]);
                                        mbufs[4]   = tbo;
                                        if (se_w->type == GGML_TYPE_PQ4_1) {
                                            uint64_t fw_va = 0; kiln_gpu_buffer * fw_bo = nullptr; uint32_t fw_st = 0;
                                            if (ensure_fwht_f32_locked(state, va_x, bo_x, static_cast<uint32_t>(se_w->ne[0]),
                                                                       static_cast<uint32_t>(x_t->ne[1]) * n_tok, mka.nb11, fw_va, fw_bo, fw_st)) {
                                                mka.src1_va = fw_va; mbufs[1] = fw_bo; mka.nb11 = fw_st; mka.nb12 = fw_st * static_cast<uint32_t>(x_t->ne[1]);
                                            }
                                        }
                                        const int wk = (se_w->type == GGML_TYPE_BF16) ? state->kernels.mul_mat_id_wmma_bf16 :
                                                       (se_w->type == GGML_TYPE_F16)  ? state->kernels.mul_mat_id_wmma_f16 :
                                                       (se_w->type == GGML_TYPE_Q4_K) ? state->kernels.mul_mat_id_wmma_q4_K_t32 :
                                                       (se_w->type == GGML_TYPE_PQ4_1) ? state->kernels.mul_mat_id_wmma_pq4_1_t32 :
                                                       state->kernels.mul_mat_id_wmma_q8_0_t32;
                                        rc = launch_async_locked(state, wk, 128u, div_ceil_u32(N, 64u), 1u,
                                                                 &mka, mbufs, 5u, 2, max_tasks);
                                        dispatched_wmma = true;
                                    }
                                }
                                if (!dispatched_wmma) {
                                    if (se_is_16b) {
                                        const int dk = (se_w->type == GGML_TYPE_BF16)
                                                     ? state->kernels.mul_mat_id_w32_r4_bf16
                                                     : state->kernels.mul_mat_id_w32_r4_f16;
                                        rc = launch_async_locked(state, dk, 32u, div_ceil_u32(N, 4u), n_used,
                                                                 &mka, mbufs, 4u, 2, n_tok);
                                    } else {
                                        if (se_w->type == GGML_TYPE_PQ4_1) {
                                            uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                                            if (!ensure_q8_pq_locked(state, va_x, bo_x, static_cast<uint32_t>(se_w->ne[0]), static_cast<uint32_t>(x_t->ne[1]) * n_tok, mka.nb11, q8_va, q8_bo, q8_st)) {
                                                ensure_idle_locked(state); return GGML_STATUS_FAILED;
                                            }
                                            mka.src1_va = q8_va; mbufs[1] = q8_bo; mka.nb11 = q8_st; mka.nb12 = q8_st * static_cast<uint32_t>(x_t->ne[1]);
                                            rc = launch_async_locked(state, state->kernels.mul_mat_id_w32_pq4_1_q8_r2, 128u, div_ceil_u32(N, 8u), n_used, &mka, mbufs, 4u, 2, n_tok);
                                        } else {
                                        const int dk = (se_w->type == GGML_TYPE_Q4_K) ? state->kernels.mul_mat_id_vec4_q4_K :
                                                       (se_w->type == GGML_TYPE_Q6_K) ? state->kernels.mul_mat_id_vec4_q6_K :
                                                       state->kernels.mul_mat_id_vec4_q8_0;
                                        rc = launch_async_locked(state, dk, 128u, div_ceil_u32(N, 4u), n_used,
                                                                 &mka, mbufs, 4u, 2, n_tok);
                                        }
                                    }
                                }
                                if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                                if (profile_ops) {
                                    (void) kiln_gpu_flush(state->gpu);
                                    ensure_idle_locked(state);
                                    state->prof_op_ns[GGML_OP_SUPER_EXPERT_ROUTE] += static_cast<uint64_t>(
                                        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                                }
                                if (collect_stats || profile_ops) {
                                    state->prof_op_nodes[GGML_OP_SUPER_EXPERT_ROUTE]++;
                                    state->prof_op_launches[GGML_OP_SUPER_EXPERT_ROUTE] += (state->prof_launches - lb);
                                    state->prof_op_barriers[GGML_OP_SUPER_EXPERT_ROUTE] += (state->prof_barriers - bb);
                                }
                                if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                                for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                                for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                                if (sync_op && state->pending_async) ensure_idle_locked(state);
                                i = k_end;
                                continue;
                            }
                        }
                    }
                }
            }

            // Pattern 19C: ADD(y_a, y_b) + SUPER_EXPERT_ROUTE(0) + MUL_MAT_ID(BF16/F16/Q4_K/Q6_K/Q8_0) +
            //              SUPER_EXPERT_ROUTE(1) + MUL + SCALE(-1,+1) + MUL + ADD
            // Handles Qwen4 modelD (QTIP + bias ADD + SE) and any overlay ending in ADD before SE bypass!
            if (node->op == GGML_OP_ADD && i + 7 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT_ID &&
                cgraph->nodes[i + 3]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                cgraph->nodes[i + 4]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 5]->op == GGML_OP_SCALE &&
                cgraph->nodes[i + 6]->op == GGML_OP_MUL &&
                cgraph->nodes[i + 7]->op == GGML_OP_ADD) {
                const int idxs8[8] = { i, i+1, i+2, i+3, i+4, i+5, i+6, i+7 };
                const ggml_op ops8[8] = {
                    GGML_OP_ADD, GGML_OP_SUPER_EXPERT_ROUTE, GGML_OP_MUL_MAT_ID,
                    GGML_OP_SUPER_EXPERT_ROUTE, GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_MUL, GGML_OP_ADD
                };
                const int out_idx = i + 7;
                if (ggml_can_fuse_subgraph_ext(cgraph, idxs8, 8, ops8, &out_idx, 1)) {
                    const ggml_tensor * add_a    = node->src[0];
                    const ggml_tensor * add_b    = node->src[1];
                    const ggml_tensor * se_slot  = cgraph->nodes[i + 1];
                    const ggml_tensor * y_se     = cgraph->nodes[i + 2];
                    const ggml_tensor * se_mask  = cgraph->nodes[i + 3];
                    const ggml_tensor * m_se     = cgraph->nodes[i + 4];
                    const ggml_tensor * inv_mask = cgraph->nodes[i + 5];
                    const ggml_tensor * m_low    = cgraph->nodes[i + 6];
                    ggml_tensor       * out_add  = cgraph->nodes[i + 7];
                    const int32_t m0 = ggml_get_op_params_i32(se_slot, 0);
                    const int32_t m1 = ggml_get_op_params_i32(se_mask, 0);
                    const float   sc = ggml_get_op_params_f32(inv_mask, 0);
                    const float   sb = ggml_get_op_params_f32(inv_mask, 1);
                    const ggml_tensor * se_w  = y_se->src[0];
                    const ggml_tensor * x_t   = y_se->src[1];
                    const ggml_tensor * ids_t = se_slot->src[0];
                    const bool se_is_16b = se_w && (se_w->type == GGML_TYPE_BF16 || se_w->type == GGML_TYPE_F16) &&
                                           ((se_w->ne[0] % 16) == 0);
                    const bool se_is_q   = se_w && (
                        (se_w->type == GGML_TYPE_Q4_K && (se_w->ne[0] % 256) == 0) ||
                        (se_w->type == GGML_TYPE_PQ4_1 && (se_w->ne[0] % 128) == 0) ||
                        (se_w->type == GGML_TYPE_Q6_K && (se_w->ne[0] % 256) == 0) ||
                        (se_w->type == GGML_TYPE_Q8_0 && (se_w->ne[0] % 32)  == 0));
                    const bool add_ok = add_a && add_b &&
                        add_a->type == GGML_TYPE_F32 && (add_b->type == GGML_TYPE_F32 || add_b->type == GGML_TYPE_F16) &&
                        ggml_are_same_shape(add_a, out_add) &&
                        (add_b->ne[0] == out_add->ne[0] || add_b->ne[0] == 1) &&
                        (add_b->ne[1] == out_add->ne[1] || add_b->ne[1] == 1) &&
                        (add_b->ne[2] == out_add->ne[2] || add_b->ne[2] == 1) &&
                        add_b->ne[3] == 1 && out_add->ne[3] == 1 &&
                        fits_u32_size(add_a->nb[2]) && fits_u32_size(add_b->nb[2]) && fits_u32_size(out_add->nb[2]);
                    const bool ok =
                        add_ok && (se_is_16b || se_is_q) && m0 == 0 && m1 == 1 && sc == -1.0f && sb == 1.0f &&
                        se_mask->src[0] == ids_t && se_mask->src[1] == se_slot->src[1] &&
                        y_se->src[2] == se_slot && inv_mask->src[0] == se_mask &&
                        ((m_se->src[0] == y_se && m_se->src[1] == se_mask) || (m_se->src[1] == y_se && m_se->src[0] == se_mask)) &&
                        ((m_low->src[0] == node && m_low->src[1] == inv_mask) || (m_low->src[1] == node && m_low->src[0] == inv_mask)) &&
                        ((out_add->src[0] == m_se && out_add->src[1] == m_low) || (out_add->src[1] == m_se && out_add->src[0] == m_low)) &&
                        out_add->type == GGML_TYPE_F32 && ggml_is_contiguous(out_add) &&
                        ggml_are_same_shape(node, out_add) && ggml_are_same_shape(y_se, out_add) &&
                        out_add->data != x_t->data && out_add->data != ids_t->data && out_add->data != se_slot->data;
                    if (ok) {
                        uint64_t va_a = 0, va_b = 0, va_sew = 0, va_x = 0, va_ids = 0, va_seids = 0, va_seslot = 0, va_out = 0;
                        kiln_gpu_buffer *bo_a=nullptr,*bo_b=nullptr,*bo_sew=nullptr,*bo_x=nullptr,*bo_ids=nullptr,*bo_seids=nullptr,*bo_seslot=nullptr,*bo_out=nullptr;
                        if (resolve_tensor_va(add_a, va_a, bo_a) &&
                            resolve_tensor_va(add_b, va_b, bo_b) &&
                            resolve_tensor_va(se_w, va_sew, bo_sew) &&
                            resolve_tensor_va(x_t, va_x, bo_x) &&
                            resolve_tensor_va(ids_t, va_ids, bo_ids) &&
                            resolve_tensor_va(se_slot->src[1], va_seids, bo_seids) &&
                            resolve_tensor_va(se_slot, va_seslot, bo_seslot) &&
                            resolve_tensor_va(out_add, va_out, bo_out)) {
                            kiln_va_range dsts[2], srcs[8];
                            int nd = 0, ns = 0;
                            if (resolve_tensor_va_range(out_add, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(se_slot, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(add_a, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(add_b, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(se_w, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(x_t, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(ids_t, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(se_slot->src[1], srcs[ns])) ++ns;
                            bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                            state->cur_barrier = need_b ? 1 : 0;
                            state->cur_issued_barrier = false;
                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                            std::chrono::steady_clock::time_point t0;
                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                            const uint32_t N      = static_cast<uint32_t>(out_add->ne[0]);
                            const uint32_t n_used = static_cast<uint32_t>(out_add->ne[1]);
                            const uint32_t n_tok  = static_cast<uint32_t>(out_add->ne[2]);

                            // 1) ADD(add_a, add_b) writes directly into out_add!
                            ggml_kiln::ka_bin_2d_t aka = {};
                            aka.src0_va = va_a;
                            aka.src1_va = va_b;
                            aka.dst_va  = va_out;
                            aka.ne0     = N;
                            aka.nb00    = static_cast<uint32_t>(add_a->nb[0]);
                            aka.nb01    = static_cast<uint32_t>(add_a->nb[1]);
                            aka.nb10    = (add_b->ne[0] == 1) ? 0u : static_cast<uint32_t>(add_b->nb[0]);
                            aka.nb11    = (add_b->ne[1] == 1) ? 0u : static_cast<uint32_t>(add_b->nb[1]);
                            aka.nb0     = static_cast<uint32_t>(out_add->nb[0]);
                            aka.nb1     = static_cast<uint32_t>(out_add->nb[1]);
                            aka.op_code = (add_b->type == GGML_TYPE_F16) ? 4u : 0u;
                            aka.nb02    = static_cast<uint32_t>(add_a->nb[2]);
                            aka.nb12    = (add_b->ne[2] == 1) ? 0u : static_cast<uint32_t>(add_b->nb[2]);
                            aka.nb2     = static_cast<uint32_t>(out_add->nb[2]);
                            kiln_gpu_buffer * abufs[3] = { bo_a, bo_b, bo_out };
                            int rc = launch_async_locked(state, state->kernels.bin_2d_f32,
                                                         64u, div_ceil_u32(N, 64u), n_used,
                                                         &aka, abufs, 3u, 1, n_tok);
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }

                            // 2) SUPER_EXPERT_ROUTE(mode=0) computes se_slot concurrently!
                            ggml_kiln::ka_super_expert_route_t srk = {};
                            srk.ids_va   = va_ids;
                            srk.se_va    = va_seids;
                            srk.dst_va   = va_seslot;
                            srk.n_used   = static_cast<uint32_t>(ids_t->ne[0]);
                            srk.n_se     = static_cast<uint32_t>(se_slot->src[1]->ne[0]);
                            srk.ids_nb0  = static_cast<uint32_t>(ids_t->nb[0]);
                            srk.ids_nb1  = static_cast<uint32_t>(ids_t->nb[1]);
                            srk.dst_nb_s = static_cast<uint32_t>(se_slot->nb[0]);
                            srk.dst_nb_t = static_cast<uint32_t>(se_slot->nb[1]);
                            srk.mode     = 0u;
                            kiln_gpu_buffer * srbufs[3] = { bo_ids, bo_seids, bo_seslot };
                            rc = launch_async_locked(state, state->kernels.super_expert_route,
                                                     64u, div_ceil_u32(srk.n_used, 64u), static_cast<uint32_t>(ids_t->ne[1]),
                                                     &srk, srbufs, 3u, 0);
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                            for (int ps = 0; ps < 4; ++ps) {
                                if (state->moe_plan[ps].ids_va == va_seslot) state->moe_plan[ps].ids_va = 0;
                            }

                            // 3) MUL_MAT_ID with skip_zero (+ skip_invalid WMMA plan for prefill!) overwrites ONLY SE slots!
                            uint32_t se_K = static_cast<uint32_t>(se_w->ne[0]);
                            if (se_w->type == GGML_TYPE_Q4_K || se_w->type == GGML_TYPE_Q6_K) se_K /= 256u;
                                else if (se_w->type == GGML_TYPE_PQ4_1) se_K /= 128u;
                            else if (se_w->type == GGML_TYPE_Q8_0) se_K /= 32u;
                            ggml_kiln::ka_mul_mat_id_t mka = {};
                            mka.src0_va  = va_sew;
                            mka.src1_va  = va_x;
                            mka.ids_va   = va_seslot;
                            mka.dst_va   = va_out;
                            mka.K        = se_K;
                            mka.N        = N;
                            mka.n_expert = static_cast<uint32_t>(se_w->ne[2]);
                            mka.n_x      = static_cast<uint32_t>(x_t->ne[1]) | 0x80000000u;
                            mka.nb01     = static_cast<uint32_t>(se_w->nb[1]);
                            mka.nb02     = static_cast<uint32_t>(se_w->nb[2]);
                            mka.nb11     = static_cast<uint32_t>(x_t->nb[1]);
                            mka.nb12     = static_cast<uint32_t>(x_t->nb[2]);
                            mka.ids_nb0  = static_cast<uint32_t>(se_slot->nb[0]);
                            mka.ids_nb1  = static_cast<uint32_t>(se_slot->nb[1]);
                            mka.dst_nb1  = static_cast<uint32_t>(out_add->nb[1]);
                            mka.dst_nb2  = static_cast<uint32_t>(out_add->nb[2]);
                            kiln_gpu_buffer * mbufs[5] = { bo_sew, bo_x, bo_seslot, bo_out, nullptr };
                            static const bool disable_wmma_id = (std::getenv("GGML_KILN_DISABLE_WMMA") != nullptr);
                            bool dispatched_wmma = false;
                            if (!disable_wmma_id && n_tok >= 8u && mka.n_expert <= 1024u && n_used <= 256u &&
                                (se_is_16b || se_w->type == GGML_TYPE_Q4_K || se_w->type == GGML_TYPE_PQ4_1 || se_w->type == GGML_TYPE_Q8_0)) {
                                uint64_t tva = 0;
                                kiln_gpu_buffer * tbo = nullptr;
                                uint32_t max_tasks = 0;
                                state->cur_barrier = 1;
                                if (ensure_moe_plan_locked(state, va_seslot, bo_seslot, mka.ids_nb0, mka.ids_nb1,
                                                           n_used, n_tok, mka.n_expert, tva, tbo, max_tasks, 32u, true)) {
                                    mka.ids_va = tva;
                                    if (!se_is_16b) mka.K = static_cast<uint32_t>(se_w->ne[0]);
                                    mbufs[4]   = tbo;
                                    if (se_w->type == GGML_TYPE_PQ4_1) {
                                        uint64_t fw_va = 0; kiln_gpu_buffer * fw_bo = nullptr; uint32_t fw_st = 0;
                                        if (ensure_fwht_f32_locked(state, va_x, bo_x, static_cast<uint32_t>(se_w->ne[0]),
                                                                   static_cast<uint32_t>(x_t->ne[1]) * n_tok, mka.nb11, fw_va, fw_bo, fw_st)) {
                                            mka.src1_va = fw_va; mbufs[1] = fw_bo; mka.nb11 = fw_st; mka.nb12 = fw_st * static_cast<uint32_t>(x_t->ne[1]);
                                        }
                                    }
                                    const int wk = (se_w->type == GGML_TYPE_BF16) ? state->kernels.mul_mat_id_wmma_bf16 :
                                                   (se_w->type == GGML_TYPE_F16)  ? state->kernels.mul_mat_id_wmma_f16 :
                                                   (se_w->type == GGML_TYPE_Q4_K) ? state->kernels.mul_mat_id_wmma_q4_K_t32 :
                                                   (se_w->type == GGML_TYPE_PQ4_1) ? state->kernels.mul_mat_id_wmma_pq4_1_t32 :
                                                   state->kernels.mul_mat_id_wmma_q8_0_t32;
                                    rc = launch_async_locked(state, wk, 128u, div_ceil_u32(N, 64u), 1u,
                                                             &mka, mbufs, 5u, 2, max_tasks);
                                    dispatched_wmma = true;
                                }
                            }
                            if (!dispatched_wmma) {
                                if (se_is_16b) {
                                    const int dk = (se_w->type == GGML_TYPE_BF16)
                                                 ? state->kernels.mul_mat_id_w32_r4_bf16
                                                 : state->kernels.mul_mat_id_w32_r4_f16;
                                    rc = launch_async_locked(state, dk, 32u, div_ceil_u32(N, 4u), n_used,
                                                             &mka, mbufs, 4u, 2, n_tok);
                                } else {
                                    if (se_w->type == GGML_TYPE_PQ4_1) {
                                        uint64_t q8_va = 0; kiln_gpu_buffer * q8_bo = nullptr; uint32_t q8_st = 0;
                                        if (!ensure_q8_pq_locked(state, va_x, bo_x, static_cast<uint32_t>(se_w->ne[0]), static_cast<uint32_t>(x_t->ne[1]) * n_tok, mka.nb11, q8_va, q8_bo, q8_st)) {
                                            ensure_idle_locked(state); return GGML_STATUS_FAILED;
                                        }
                                        mka.src1_va = q8_va; mbufs[1] = q8_bo; mka.nb11 = q8_st; mka.nb12 = q8_st * static_cast<uint32_t>(x_t->ne[1]);
                                        rc = launch_async_locked(state, state->kernels.mul_mat_id_w32_pq4_1_q8_r2, 128u, div_ceil_u32(N, 8u), n_used, &mka, mbufs, 4u, 2, n_tok);
                                    } else {
                                    const int dk = (se_w->type == GGML_TYPE_Q4_K) ? state->kernels.mul_mat_id_vec4_q4_K :
                                                   (se_w->type == GGML_TYPE_Q6_K) ? state->kernels.mul_mat_id_vec4_q6_K :
                                                   state->kernels.mul_mat_id_vec4_q8_0;
                                    rc = launch_async_locked(state, dk, 128u, div_ceil_u32(N, 4u), n_used,
                                                             &mka, mbufs, 4u, 2, n_tok);
                                    }
                                }
                            }
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }

                            if (profile_ops) {
                                (void) kiln_gpu_flush(state->gpu);
                                ensure_idle_locked(state);
                                state->prof_op_ns[GGML_OP_SUPER_EXPERT_ROUTE] += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                            }
                            if (collect_stats || profile_ops) {
                                state->prof_op_nodes[GGML_OP_SUPER_EXPERT_ROUTE]++;
                                state->prof_op_launches[GGML_OP_SUPER_EXPERT_ROUTE] += (state->prof_launches - lb);
                                state->prof_op_barriers[GGML_OP_SUPER_EXPERT_ROUTE] += (state->prof_barriers - bb);
                            }
                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                            for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                            for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                            i += 7;
                            continue;
                        }
                    }
                }
            }

            // Pattern 19: BITCOS_MUL_MAT[_ID] + SPARSE_CSR_MUL_MAT[_ID] + ADD -> fused BITCOS+CSR
            if ((node->op == GGML_OP_BITCOS_MUL_MAT || node->op == GGML_OP_BITCOS_MUL_MAT_ID) &&
                i + 2 < cgraph->n_nodes &&
                ((node->op == GGML_OP_BITCOS_MUL_MAT && cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT) ||
                 (node->op == GGML_OP_BITCOS_MUL_MAT_ID && cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID)) &&
                cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                ggml_can_fuse_subgraph(cgraph, i, { node->op, cgraph->nodes[i + 1]->op, GGML_OP_ADD }, { i + 2 })) {
                const struct ggml_tensor * csr_n = cgraph->nodes[i + 1];
                const struct ggml_tensor * add_n = cgraph->nodes[i + 2];
                const bool is_id = (node->op == GGML_OP_BITCOS_MUL_MAT_ID);
                const bool add_ok = ((add_n->src[0] == node && add_n->src[1] == csr_n) ||
                                     (add_n->src[0] == csr_n && add_n->src[1] == node));
                const bool x_ok   = (csr_n->src[3] == node->src[4]) &&
                                    (!is_id || csr_n->src[4] == node->src[5]) &&
                                    ggml_are_same_shape(node, add_n) &&
                                    ggml_are_same_shape(csr_n, add_n) &&
                                    add_n->type == GGML_TYPE_F32 &&
                                    ggml_is_contiguous(add_n);
                if (add_ok && x_ok) {
                    kiln_va_range dst_r = { 0u, 0u };
                    const bool have_d = resolve_tensor_va_range(add_n, dst_r);
                    kiln_va_range srcs[10];
                    int ns = 0;
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (node->src[s] && resolve_tensor_va_range(node->src[s], srcs[ns])) ++ns;
                    }
                    for (int s = 0; s < 3; ++s) {
                        if (csr_n->src[s] && resolve_tensor_va_range(csr_n->src[s], srcs[ns])) ++ns;
                    }
                    bool need_b = force_barrier || check_hazard_ranges(state, &dst_r, have_d ? 1 : 0, srcs, ns);
                    state->cur_barrier = need_b ? 1 : 0;
                    state->cur_issued_barrier = false;
                    const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                    std::chrono::steady_clock::time_point t0;
                    if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }
                    enum ggml_status st = dispatch_bitcos_locked(state, node, csr_n, add_n);
                    if (st != GGML_STATUS_SUCCESS) { ensure_idle_locked(state); return st; }
                    if (profile_ops) {
                        (void) kiln_gpu_flush(state->gpu);
                        ensure_idle_locked(state);
                        state->prof_op_ns[node->op] += static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                    }
                    if (collect_stats || profile_ops) {
                        state->prof_op_nodes[node->op]++;
                        state->prof_op_launches[node->op] += (state->prof_launches - lb);
                        state->prof_op_barriers[node->op] += (state->prof_barriers - bb);
                    }
                    if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                    if (have_d) record_dirty_range_locked(state, dst_r);
                    for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                    if (sync_op && state->pending_async) ensure_idle_locked(state);
                    i += 2;
                    continue;
                }
            }

            // Pattern 20: L2_CLIP: SQR + SUM_ROWS + SQRT + SCALE + CLAMP + DIV -> l2_clip_f32
            if (node->op == GGML_OP_SQR && i + 5 < cgraph->n_nodes &&
                node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node) &&
                ggml_can_fuse_subgraph(cgraph, i,
                    { GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT, GGML_OP_SCALE, GGML_OP_CLAMP, GGML_OP_DIV },
                    { i + 5 })) {
                const struct ggml_tensor * x      = node->src[0];
                const struct ggml_tensor * n_sum  = cgraph->nodes[i + 1];
                const struct ggml_tensor * n_sqrt = cgraph->nodes[i + 2];
                const struct ggml_tensor * n_sc   = cgraph->nodes[i + 3];
                const struct ggml_tensor * n_clmp = cgraph->nodes[i + 4];
                const struct ggml_tensor * n_div  = cgraph->nodes[i + 5];
                const float cmin = ggml_get_op_params_f32(n_clmp, 0);
                const float cmax = ggml_get_op_params_f32(n_clmp, 1);
                if (n_sum->src[0] == node && n_sqrt->src[0] == n_sum &&
                    n_sc->src[0] == n_sqrt && n_clmp->src[0] == n_sc &&
                    n_div->src[0] == x && n_div->src[1] == n_clmp &&
                    n_div->type == GGML_TYPE_F32 && ggml_is_contiguous(n_div) &&
                    ggml_are_same_shape(n_div, x) && cmin > 0.0f &&
                    fits_u32(ggml_nrows(x)) && fits_u32(x->ne[0]) && fits_u32_size(x->nb[1])) {
                    uint64_t vax = 0, vad = 0;
                    kiln_gpu_buffer * box = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(x, vax, box) && resolve_tensor_va(n_div, vad, bod)) {
                        kiln_va_range dst_r = { 0u, 0u }, src_r = { 0u, 0u };
                        const bool have_d = resolve_tensor_va_range(n_div, dst_r);
                        const bool have_s = resolve_tensor_va_range(x, src_r);
                        bool need_b = force_barrier || check_hazard_ranges(state, &dst_r, have_d ? 1 : 0, &src_r, have_s ? 1 : 0);
                        state->cur_barrier = need_b ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        ggml_kiln::ka_l2_clip_t ka = {};
                        ka.src_va = vax;
                        ka.dst_va = vad;
                        ka.ne0    = static_cast<uint32_t>(x->ne[0]);
                        ka.nb01   = static_cast<uint32_t>(x->nb[1]);
                        ka.scale  = ggml_get_op_params_f32(n_sc, 0);
                        ka.bias   = ggml_get_op_params_f32(n_sc, 1);
                        ka.cmin   = cmin;
                        ka.cmax   = cmax;
                        kiln_gpu_buffer * bufs[2] = { box, bod };
                        int rc = launch_async_locked(state, state->kernels.l2_clip_f32,
                                                     64u, static_cast<uint32_t>(ggml_nrows(x)), 1u,
                                                     &ka, bufs, 2u, 1);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_SQR] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_SQR]++;
                            state->prof_op_launches[GGML_OP_SQR] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_SQR] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        if (have_d) record_dirty_range_locked(state, dst_r);
                        if (have_s) state->read_ranges.push_back(src_r);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 5;
                        continue;
                    }
                }
            }

            // Pattern 21: MSG_GATE: MUL(fg, h) + SUB(h, t0) + MUL(mg, msg) + ADD(t1, t2) -> msg_gate_f32
            if (node->op == GGML_OP_MUL && i + 3 < cgraph->n_nodes &&
                node->type == GGML_TYPE_F32 &&
                ggml_can_fuse_subgraph(cgraph, i,
                    { GGML_OP_MUL, GGML_OP_SUB, GGML_OP_MUL, GGML_OP_ADD },
                    { i + 3 })) {
                const struct ggml_tensor * n_sub  = cgraph->nodes[i + 1];
                const struct ggml_tensor * n_mul1 = cgraph->nodes[i + 2];
                const struct ggml_tensor * n_add  = cgraph->nodes[i + 3];
                const struct ggml_tensor * h = n_sub->src[0];
                const struct ggml_tensor * fg = (node->src[0] == h) ? node->src[1] :
                                                ((node->src[1] == h) ? node->src[0] : nullptr);
                const struct ggml_tensor * mg  = n_mul1->src[0];
                const struct ggml_tensor * msg = n_mul1->src[1];
                if (fg && n_sub->src[1] == node &&
                    ((n_add->src[0] == n_sub && n_add->src[1] == n_mul1) ||
                     (n_add->src[1] == n_sub && n_add->src[0] == n_mul1)) &&
                    h->type == GGML_TYPE_F32 && fg->type == GGML_TYPE_F32 &&
                    mg->type == GGML_TYPE_F32 && msg->type == GGML_TYPE_F32 &&
                    n_add->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(h) && ggml_is_contiguous(fg) &&
                    ggml_is_contiguous(mg) && ggml_is_contiguous(msg) &&
                    ggml_is_contiguous(n_add) &&
                    ggml_are_same_shape(h, fg) && ggml_are_same_shape(h, mg) &&
                    ggml_are_same_shape(h, msg) && ggml_are_same_shape(h, n_add) &&
                    fits_u32(ggml_nelements(n_add))) {
                    uint64_t vah = 0, vafg = 0, vamg = 0, vamsg = 0, vad = 0;
                    kiln_gpu_buffer * boh = nullptr, * bofg = nullptr, * bomg = nullptr, * bomsg = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(h, vah, boh) && resolve_tensor_va(fg, vafg, bofg) &&
                        resolve_tensor_va(mg, vamg, bomg) && resolve_tensor_va(msg, vamsg, bomsg) &&
                        resolve_tensor_va(n_add, vad, bod)) {
                        kiln_va_range dst_r = { 0u, 0u }, src_r[4];
                        const bool have_d = resolve_tensor_va_range(n_add, dst_r);
                        int ns = 0;
                        if (resolve_tensor_va_range(h, src_r[ns])) ns++;
                        if (resolve_tensor_va_range(fg, src_r[ns])) ns++;
                        if (resolve_tensor_va_range(mg, src_r[ns])) ns++;
                        if (resolve_tensor_va_range(msg, src_r[ns])) ns++;
                        bool need_b = force_barrier || check_hazard_ranges(state, &dst_r, have_d ? 1 : 0, src_r, ns);
                        state->cur_barrier = need_b ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        const uint32_t n = static_cast<uint32_t>(ggml_nelements(n_add));
                        ggml_kiln::ka_msg_gate_t ka = {};
                        ka.h_va   = vah;
                        ka.fg_va  = vafg;
                        ka.mg_va  = vamg;
                        ka.msg_va = vamsg;
                        ka.dst_va = vad;
                        ka.n      = n;
                        kiln_gpu_buffer * bufs[5] = { boh, bofg, bomg, bomsg, bod };
                        int rc = launch_async_locked(state, state->kernels.msg_gate_f32,
                                                     64u, div_ceil_u32(n, 256u), 1u,
                                                     &ka, bufs, 5u, 1);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_ADD] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_ADD]++;
                            state->prof_op_launches[GGML_OP_ADD] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_ADD] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        if (have_d) record_dirty_range_locked(state, dst_r);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(src_r[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 3;
                        continue;
                    }
                }
            }

            // Pattern 23: INKLING_SCONV_BS1: CONCAT(conv_prev, x_T, 0) + VIEW + VIEW + CPY + SSM_CONV + RESHAPE + ADD + SCALE
            // Collapses 5 GPU launches + 4 barriers -> 1 kernel per ShortConv (176x/tok on Inkling2 decode!)
            if (node->op == GGML_OP_CONCAT && i + 7 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_VIEW &&
                cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
                cgraph->nodes[i + 3]->op == GGML_OP_CPY &&
                cgraph->nodes[i + 4]->op == GGML_OP_SSM_CONV &&
                cgraph->nodes[i + 5]->op == GGML_OP_RESHAPE &&
                cgraph->nodes[i + 6]->op == GGML_OP_ADD &&
                cgraph->nodes[i + 7]->op == GGML_OP_SCALE) {
                const int idxs7[7] = { i + 0, i + 1, i + 3, i + 4, i + 5, i + 6, i + 7 };
                static const ggml_op ops7[7] = {
                    GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV,
                    GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE,
                };
                const int outs2[2] = { i + 3, i + 7 };
                if (ggml_can_fuse_subgraph_ext(cgraph, idxs7, 7, ops7, outs2, 2)) {
                    const ggml_tensor * bx        = cgraph->nodes[i + 0];
                    const ggml_tensor * new_conv  = cgraph->nodes[i + 1];
                    ggml_tensor       * dst_slice = cgraph->nodes[i + 2];
                    const ggml_tensor * cpy_n     = cgraph->nodes[i + 3];
                    const ggml_tensor * conv_out  = cgraph->nodes[i + 4];
                    const ggml_tensor * conv_2d   = cgraph->nodes[i + 5];
                    const ggml_tensor * add_n     = cgraph->nodes[i + 6];
                    ggml_tensor       * out_n     = cgraph->nodes[i + 7];
                    const ggml_tensor * conv_prev = bx->src[0];
                    const ggml_tensor * x_T       = bx->src[1];
                    const ggml_tensor * conv_w    = conv_out->src[1];
                    const ggml_tensor * x_2d      = (add_n->src[0] == conv_2d) ? add_n->src[1]
                                                  : (add_n->src[1] == conv_2d ? add_n->src[0] : nullptr);
                    const int32_t cdim = ggml_get_op_params_i32(bx, 0);
                    const float   sc   = ggml_get_op_params_f32(out_n, 0);
                    const float   sb   = ggml_get_op_params_f32(out_n, 1);
                    const bool ok =
                        conv_prev && x_T && conv_w && x_2d && cdim == 0 && sb == 0.0f &&
                        bx->ne[2] == 1 && bx->ne[3] == 1 && x_T->ne[0] == 1 && x_T->ne[2] == 1 &&
                        conv_prev->ne[0] >= 1 && conv_prev->ne[1] == bx->ne[1] && conv_prev->ne[2] == 1 &&
                        conv_w->ne[0] == bx->ne[0] && conv_w->ne[1] == bx->ne[1] &&
                        new_conv->view_src == bx && new_conv->view_offs == bx->nb[0] &&
                        new_conv->ne[0] == conv_prev->ne[0] && new_conv->ne[1] == conv_prev->ne[1] &&
                        cpy_n->src[0] == new_conv && cpy_n->src[1] == dst_slice &&
                        conv_out->src[0] == bx && conv_2d->src[0] == conv_out && out_n->src[0] == add_n &&
                        x_T->data == x_2d->data && x_2d->ne[0] == bx->ne[1] && x_2d->ne[1] == 1 &&
                        conv_prev->type == GGML_TYPE_F32 && x_2d->type == GGML_TYPE_F32 &&
                        conv_w->type == GGML_TYPE_F32 && dst_slice->type == GGML_TYPE_F32 &&
                        out_n->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(conv_prev) && ggml_is_contiguous(x_2d) &&
                        ggml_is_contiguous(dst_slice) && ggml_is_contiguous(out_n) &&
                        conv_w->nb[0] == sizeof(float) && fits_u32_size(conv_w->nb[1]) &&
                        out_n->data != conv_prev->data && out_n->data != dst_slice->data;
                    if (ok) {
                        uint64_t vax = 0, vaprev = 0, vaw = 0, vadst_s = 0, vadst_o = 0;
                        kiln_gpu_buffer *box=nullptr,*boprev=nullptr,*bow=nullptr,*bodst_s=nullptr,*bodst_o=nullptr;
                        if (resolve_tensor_va(x_2d, vax, box) &&
                            resolve_tensor_va(conv_prev, vaprev, boprev) &&
                            resolve_tensor_va(conv_w, vaw, bow) &&
                            resolve_tensor_va(dst_slice, vadst_s, bodst_s) &&
                            resolve_tensor_va(out_n, vadst_o, bodst_o)) {
                            kiln_va_range dsts[2], srcs[3];
                            int nd = 0, ns = 0;
                            if (resolve_tensor_va_range(dst_slice, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(out_n, dsts[nd])) ++nd;
                            if (resolve_tensor_va_range(x_2d, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(conv_prev, srcs[ns])) ++ns;
                            if (resolve_tensor_va_range(conv_w, srcs[ns])) ++ns;
                            bool need_b = force_barrier || check_hazard_ranges(state, dsts, nd, srcs, ns);
                            state->cur_barrier = need_b ? 1 : 0;
                            state->cur_issued_barrier = false;
                            const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                            std::chrono::steady_clock::time_point t0;
                            if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                            ggml_kiln::ka_inkling_sconv_bs1_t ka = {};
                            ka.x_va         = vax;
                            ka.prev_va      = vaprev;
                            ka.w_va         = vaw;
                            ka.dst_state_va = vadst_s;
                            ka.dst_out_va   = vadst_o;
                            ka.C            = static_cast<uint32_t>(bx->ne[1]);
                            ka.d_conv       = static_cast<uint32_t>(conv_prev->ne[0]);
                            ka.w_nb1        = static_cast<uint32_t>(conv_w->nb[1]);
                            ka.scale        = sc;
                            kiln_gpu_buffer * bufs[5] = { box, boprev, bow, bodst_s, bodst_o };
                            int rc = launch_async_locked(state, state->kernels.inkling_sconv_bs1_f32,
                                                         64u, div_ceil_u32(ka.C, 64u), 1u,
                                                         &ka, bufs, 5u, 4);
                            if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                            if (profile_ops) {
                                (void) kiln_gpu_flush(state->gpu);
                                ensure_idle_locked(state);
                                state->prof_op_ns[GGML_OP_SSM_CONV] += static_cast<uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                            }
                            if (collect_stats || profile_ops) {
                                state->prof_op_nodes[GGML_OP_SSM_CONV]++;
                                state->prof_op_launches[GGML_OP_SSM_CONV] += (state->prof_launches - lb);
                                state->prof_op_barriers[GGML_OP_SSM_CONV] += (state->prof_barriers - bb);
                            }
                            if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                            for (int d = 0; d < nd; ++d) record_dirty_range_locked(state, dsts[d]);
                            for (int s = 0; s < ns; ++s) state->read_ranges.push_back(srcs[s]);
                            if (sync_op && state->pending_async) ensure_idle_locked(state);
                            i += 7;
                            continue;
                        }
                    }
                }
            }

            // Pattern 22: ADD_SCALE: ADD(a, b) + SCALE(t, s, bias) -> add_scale_f32
            if (node->op == GGML_OP_ADD && i + 1 < cgraph->n_nodes &&
                node->type == GGML_TYPE_F32 &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ADD, GGML_OP_SCALE }, { i + 1 })) {
                const struct ggml_tensor * a = node->src[0];
                const struct ggml_tensor * b = node->src[1];
                const struct ggml_tensor * n_sc = cgraph->nodes[i + 1];
                if (n_sc->src[0] == node &&
                    a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                    n_sc->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(n_sc) &&
                    ggml_are_same_shape(a, b) && ggml_are_same_shape(a, n_sc) &&
                    fits_u32(ggml_nelements(n_sc))) {
                    uint64_t vaa = 0, vab = 0, vad = 0;
                    kiln_gpu_buffer * boa = nullptr, * bob = nullptr, * bod = nullptr;
                    if (resolve_tensor_va(a, vaa, boa) && resolve_tensor_va(b, vab, bob) &&
                        resolve_tensor_va(n_sc, vad, bod)) {
                        kiln_va_range dst_r = { 0u, 0u }, src_r[2];
                        const bool have_d = resolve_tensor_va_range(n_sc, dst_r);
                        int ns = 0;
                        if (resolve_tensor_va_range(a, src_r[ns])) ns++;
                        if (resolve_tensor_va_range(b, src_r[ns])) ns++;
                        bool need_b = force_barrier || check_hazard_ranges(state, &dst_r, have_d ? 1 : 0, src_r, ns);
                        state->cur_barrier = need_b ? 1 : 0;
                        state->cur_issued_barrier = false;
                        const uint64_t lb = state->prof_launches, bb = state->prof_barriers;
                        std::chrono::steady_clock::time_point t0;
                        if (profile_ops) { ensure_idle_locked(state); t0 = std::chrono::steady_clock::now(); }

                        const uint32_t n = static_cast<uint32_t>(ggml_nelements(n_sc));
                        ggml_kiln::ka_add_scale_t ka = {};
                        ka.a_va   = vaa;
                        ka.b_va   = vab;
                        ka.dst_va = vad;
                        ka.n      = n;
                        ka.scale  = ggml_get_op_params_f32(n_sc, 0);
                        ka.bias   = ggml_get_op_params_f32(n_sc, 1);
                        kiln_gpu_buffer * bufs[3] = { boa, bob, bod };
                        int rc = launch_async_locked(state, state->kernels.add_scale_f32,
                                                     64u, div_ceil_u32(n, 256u), 1u,
                                                     &ka, bufs, 3u, 1);
                        if (rc != 0) { ensure_idle_locked(state); return GGML_STATUS_FAILED; }
                        if (profile_ops) {
                            (void) kiln_gpu_flush(state->gpu);
                            ensure_idle_locked(state);
                            state->prof_op_ns[GGML_OP_ADD] += static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                        }
                        if (collect_stats || profile_ops) {
                            state->prof_op_nodes[GGML_OP_ADD]++;
                            state->prof_op_launches[GGML_OP_ADD] += (state->prof_launches - lb);
                            state->prof_op_barriers[GGML_OP_ADD] += (state->prof_barriers - bb);
                        }
                        if (state->cur_issued_barrier) { state->dirty_ranges.clear(); state->read_ranges.clear(); }
                        if (have_d) record_dirty_range_locked(state, dst_r);
                        for (int s = 0; s < ns; ++s) state->read_ranges.push_back(src_r[s]);
                        if (sync_op && state->pending_async) ensure_idle_locked(state);
                        i += 1;
                        continue;
                    }
                }
            }
        }

        // DAG hazard check: only emit an AQL pipeline barrier on RAW, WAW, or WAR overlap.
        bool need_barrier = force_barrier;
        kiln_va_range dst_rng = { 0u, 0u };
        const bool have_dst = resolve_tensor_va_range(node, dst_rng);
        kiln_va_range src_rngs[GGML_MAX_SRC];
        int n_src_rngs = 0;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (node->src[s] && resolve_tensor_va_range(node->src[s], src_rngs[n_src_rngs])) {
                ++n_src_rngs;
            }
        }
        if (!need_barrier && (!state->dirty_ranges.empty() || !state->read_ranges.empty())) {
            if (have_dst) {
                for (const auto & dr : state->dirty_ranges) {
                    if (ranges_overlap(dst_rng, dr)) {
                        need_barrier = true;
                        break;
                    }
                }
                for (const auto & rr : state->read_ranges) {
                    if (need_barrier) break;
                    if (ranges_overlap(dst_rng, rr)) {
                        need_barrier = true;
                        break;
                    }
                }
            }
            for (int s = 0; !need_barrier && s < n_src_rngs; ++s) {
                for (const auto & dr : state->dirty_ranges) {
                    if (ranges_overlap(src_rngs[s], dr)) {
                        need_barrier = true;
                        break;
                    }
                }
            }
            // Shared SVDQuant scratch buffer hazard check for FLUTE ops with rank > 0.
            if (!need_barrier &&
                (node->op == GGML_OP_FLUTE_LUT_MUL_MAT || node->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID) &&
                state->svdq_z_bo) {
                int32_t op_p[3] = { 0, 0, 0 };
                std::memcpy(op_p, node->op_params, sizeof(op_p));
                if (op_p[2] > 0) {
                    kiln_va_range z_rng = {
                        kiln_gpu_buffer_address(state->svdq_z_bo),
                        kiln_gpu_buffer_address(state->svdq_z_bo) + state->svdq_z_sz
                    };
                    for (const auto & dr : state->dirty_ranges) {
                        if (ranges_overlap(z_rng, dr)) {
                            need_barrier = true;
                            break;
                        }
                    }
                }
            }
        }

        state->cur_barrier        = need_barrier ? 1 : 0;
        state->cur_issued_barrier = false;

        const uint64_t launches_before = state->prof_launches;
        const uint64_t barriers_before = state->prof_barriers;
        std::chrono::steady_clock::time_point t0;
        if (profile_ops) {
            ensure_idle_locked(state);
            t0 = std::chrono::steady_clock::now();
        }

        enum ggml_status st = compute_node_locked(state, node);
        if (st != GGML_STATUS_SUCCESS) {
            ensure_idle_locked(state);
            return st;
        }
        if (profile_ops) {
            (void) kiln_gpu_flush(state->gpu);
            ensure_idle_locked(state);
            const auto t1 = std::chrono::steady_clock::now();
            state->prof_op_ns[node->op] += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        }
        if (collect_stats || profile_ops) {
            state->prof_op_nodes[node->op]++;
            state->prof_op_launches[node->op] += (state->prof_launches - launches_before);
            state->prof_op_barriers[node->op] += (state->prof_barriers - barriers_before);
        }

        if (state->cur_issued_barrier) {
            state->dirty_ranges.clear();
            state->read_ranges.clear();
        }
        if (have_dst) {
            record_dirty_range_locked(state, dst_rng);
        }
        for (int s = 0; s < n_src_rngs; ++s) {
            state->read_ranges.push_back(src_rngs[s]);
        }
        if ((node->op == GGML_OP_FLUTE_LUT_MUL_MAT || node->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID) &&
            state->svdq_z_bo) {
            int32_t op_p[3] = { 0, 0, 0 };
            std::memcpy(op_p, node->op_params, sizeof(op_p));
            if (op_p[2] > 0) {
                record_dirty_range_locked(state, {
                    kiln_gpu_buffer_address(state->svdq_z_bo),
                    kiln_gpu_buffer_address(state->svdq_z_bo) + state->svdq_z_sz
                });
            }
        }

        if (sync_op && state->pending_async) {
            int wrc = kiln_gpu_wait_idle(state->gpu, KILN_WAIT_TIMEOUT_MS);
            state->pending_async = false;
            state->dirty_ranges.clear();
            state->read_ranges.clear();
            if (wrc != 0) {
                GGML_LOG_ERROR("KILN: SYNC_OP wait_idle failed (rc=%d) after op=%s name=%s ne=[%lld,%lld,%lld,%lld]\n",
                               wrc, ggml_op_name(node->op), node->name,
                               (long long)node->ne[0], (long long)node->ne[1],
                               (long long)node->ne[2], (long long)node->ne[3]);
                return GGML_STATUS_FAILED;
            }
        }
    }

    if (cap_graph) {
        if (state->buf_alloc_gen == start_alloc_gen &&
            kiln_gpu_graph_end(state->gpu, cap_graph) == 0 &&
            kiln_gpu_graph_count(cap_graph) > 0) {
            int victim = 0;
            uint64_t best_tick = UINT64_MAX;
            for (int g = 0; g < kiln_device_state::MAX_CAPTURED_GRAPHS; ++g) {
                if (!state->captured_graphs[g].graph) { victim = g; break; }
                if (state->captured_graphs[g].last_use < best_tick) {
                    best_tick = state->captured_graphs[g].last_use;
                    victim = g;
                }
            }
            auto & slot = state->captured_graphs[victim];
            if (slot.graph) {
                ensure_idle_locked(state);
                kiln_gpu_graph_destroy(slot.graph);
            }
            slot.graph    = cap_graph;
            slot.hash     = cur_hash;
            slot.hash2    = cur_hash2;
            slot.n_nodes  = cgraph->n_nodes;
            slot.last_use = ++state->captured_graph_tick;
            cap_graph     = nullptr;
        } else {
            kiln_gpu_graph_destroy(cap_graph);
            cap_graph = nullptr;
        }
    }

    if (state->pending_async) {
        (void) kiln_gpu_flush(state->gpu);
    }
    if (collect_stats || profile_ops) {
        state->prof_cpu_enq_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - enq_t0).count());
    }
    if (sync_graph) {
        ensure_idle_locked(state);
    }
    return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i ggml_backend_kiln_i = {
    /* .get_name            = */ ggml_backend_kiln_get_name,
    /* .free                = */ ggml_backend_kiln_free,
    /* .set_tensor_async    = */ NULL,
    /* .get_tensor_async    = */ NULL,
    /* .set_tensor_2d_async = */ NULL,
    /* .get_tensor_2d_async = */ NULL,
    /* .cpy_tensor_async    = */ NULL,
    /* .synchronize         = */ ggml_backend_kiln_synchronize,
    /* .graph_plan_create   = */ NULL,
    /* .graph_plan_free     = */ NULL,
    /* .graph_plan_update   = */ NULL,
    /* .graph_plan_compute  = */ NULL,
    /* .graph_compute       = */ ggml_backend_kiln_graph_compute,
    /* .event_record        = */ NULL,
    /* .event_wait          = */ NULL,
    /* .graph_optimize      = */ NULL,
};

// ============================================================================
// Device interface
// ============================================================================

static const char * ggml_backend_kiln_device_get_name(ggml_backend_dev_t dev) {
    auto * state = static_cast<kiln_device_state *>(dev->context);
    return state->dev_name.c_str();
}

static const char * ggml_backend_kiln_device_get_description(ggml_backend_dev_t dev) {
    auto * state = static_cast<kiln_device_state *>(dev->context);
    return state->dev_desc.c_str();
}

static void ggml_backend_kiln_device_get_memory(ggml_backend_dev_t dev,
                                                  size_t * free,
                                                  size_t * total) {
    auto * state = static_cast<kiln_device_state *>(dev->context);
    *free  = 0;
    *total = 0;
    if (!state || !state->gpu) {
        return;
    }
    struct kiln_gpu_memory mem = {};
    if (kiln_gpu_get_memory(state->gpu, &mem) == 0) {
        if (!state->is_igpu && mem.vram_total > 0) {
            *total = static_cast<size_t>(mem.vram_total);
            *free  = static_cast<size_t>(mem.vram_total > mem.vram_used ? (mem.vram_total - mem.vram_used) : 0u);
        } else if (mem.gtt_total > 0) {
            *total = static_cast<size_t>(mem.gtt_total);
            *free  = static_cast<size_t>(mem.gtt_total > mem.gtt_used ? (mem.gtt_total - mem.gtt_used) : 0u);
        } else {
            *total = static_cast<size_t>(mem.vram_total);
            *free  = static_cast<size_t>(mem.vram_total > mem.vram_used ? (mem.vram_total - mem.vram_used) : 0u);
        }
    }
}

static enum ggml_backend_dev_type ggml_backend_kiln_device_get_type(ggml_backend_dev_t dev) {
    auto * state = static_cast<kiln_device_state *>(dev->context);
    return (state && state->is_igpu) ? GGML_BACKEND_DEVICE_TYPE_IGPU
                                     : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_kiln_device_get_props(ggml_backend_dev_t dev,
                                                 struct ggml_backend_dev_props * props) {
    auto * state = static_cast<kiln_device_state *>(dev->context);
    props->name        = ggml_backend_kiln_device_get_name(dev);
    props->description = ggml_backend_kiln_device_get_description(dev);
    props->type        = ggml_backend_kiln_device_get_type(dev);
    ggml_backend_kiln_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->device_id   = nullptr;
    props->caps        = {
        /* .async                = */ true,
        /* .host_buffer          = */ false,
        /* .buffer_from_host_ptr = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ !(state && state->is_igpu),
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_buffer_type_t ggml_backend_kiln_device_get_buffer_type(ggml_backend_dev_t dev) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface   = */ ggml_backend_kiln_buffer_type_i,
        /* .device  = */ dev,
        /* .context = */ dev->context,
    };
    buft.device  = dev;
    buft.context = dev->context;
    return &buft;
}

static ggml_backend_t ggml_backend_kiln_device_init_backend(ggml_backend_dev_t dev,
                                                              const char * params) {
    GGML_UNUSED(params);
    auto * state = static_cast<kiln_device_state *>(dev->context);
    if (!state || !state->available) {
        return nullptr;
    }

    auto * bctx = new kiln_backend_context();
    bctx->state  = state;
    bctx->device = 0;
    bctx->name   = state->dev_name;

    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_kiln_guid(),
        /* .iface   = */ ggml_backend_kiln_i,
        /* .device  = */ dev,
        /* .context = */ bctx,
    };
    return backend;
}

static bool ggml_backend_kiln_device_supports_op(ggml_backend_dev_t dev,
                                                   const struct ggml_tensor * op) {
    auto * state = dev ? static_cast<kiln_device_state *>(dev->context) : nullptr;
    const bool ok = kiln_supports_op_impl(op, state && state->is_gfx12);
    if (!ok && op && std::getenv("GGML_KILN_LOG_UNSUPPORTED") != nullptr) {
        const char * s0t = op->src[0] ? ggml_type_name(op->src[0]->type) : "-";
        const char * s1t = op->src[1] ? ggml_type_name(op->src[1]->type) : "-";
        GGML_LOG_INFO("KILN_UNSUP: op=%s dst=%s src0=%s src1=%s\n",
                      ggml_op_name(op->op), ggml_type_name(op->type), s0t, s1t);
    }
    return ok;
}

static bool ggml_backend_kiln_device_supports_buft(ggml_backend_dev_t dev,
                                                     ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return is_kiln_buft(buft);
}

static bool ggml_backend_kiln_device_offload_op(ggml_backend_dev_t dev,
                                                  const struct ggml_tensor * op) {
    if (!op || !ggml_backend_kiln_device_supports_op(dev, op)) {
        return false;
    }
    return (op->op == GGML_OP_MUL_MAT && op->ne[1] >= 32) ||
           (op->op == GGML_OP_MUL_MAT_ID && op->ne[2] >= 32);
}

static const struct ggml_backend_device_i ggml_backend_kiln_device_i = {
    /* .get_name             = */ ggml_backend_kiln_device_get_name,
    /* .get_description      = */ ggml_backend_kiln_device_get_description,
    /* .get_memory           = */ ggml_backend_kiln_device_get_memory,
    /* .get_type             = */ ggml_backend_kiln_device_get_type,
    /* .get_props            = */ ggml_backend_kiln_device_get_props,
    /* .init_backend         = */ ggml_backend_kiln_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_kiln_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_kiln_device_supports_op,
    /* .supports_buft        = */ ggml_backend_kiln_device_supports_buft,
    /* .offload_op           = */ ggml_backend_kiln_device_offload_op,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// ============================================================================
// Registry interface
// ============================================================================

static const char * ggml_backend_kiln_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "KILN";
}

static size_t ggml_backend_kiln_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    kiln_device_state * state = get_device_state();
    return state->available ? 1u : 0u;
}

static ggml_backend_dev_t ggml_backend_kiln_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    kiln_device_state * state = get_device_state();
    if (!state->available || index != 0u) {
        return nullptr;
    }
    static struct ggml_backend_device dev = {
        /* .iface   = */ ggml_backend_kiln_device_i,
        /* .reg     = */ reg,
        /* .context = */ state,
    };
    dev.reg     = reg;
    dev.context = state;
    return &dev;
}

static const struct ggml_backend_reg_i ggml_backend_kiln_reg_i = {
    /* .get_name         = */ ggml_backend_kiln_reg_get_name,
    /* .get_device_count = */ ggml_backend_kiln_reg_get_device_count,
    /* .get_device       = */ ggml_backend_kiln_reg_get_device,
    /* .get_proc_address = */ NULL,
};

} // anonymous namespace

// ============================================================================
// Public C API
// ============================================================================

ggml_backend_reg_t ggml_backend_kiln_reg(void) {
    static struct ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_kiln_reg_i,
        /* .context     = */ nullptr,
    };
    return &reg;
}

int ggml_backend_kiln_get_device_count(void) {
    return static_cast<int>(ggml_backend_kiln_reg_get_device_count(ggml_backend_kiln_reg()));
}

bool ggml_backend_kiln_has_npu(int device) {
    if (device != 0) {
        return false;
    }
    kiln_device_state * state = get_device_state();
    return state->available && state->has_npu;
}

ggml_backend_buffer_type_t ggml_backend_kiln_buffer_type(int device) {
    if (device != 0) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_kiln_reg_get_device(ggml_backend_kiln_reg(), 0);
    return dev ? ggml_backend_kiln_device_get_buffer_type(dev) : nullptr;
}

ggml_backend_t ggml_backend_kiln_init(int device) {
    if (device != 0) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_kiln_reg_get_device(ggml_backend_kiln_reg(), 0);
    return dev ? ggml_backend_kiln_device_init_backend(dev, nullptr) : nullptr;
}

bool ggml_backend_is_kiln(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_kiln_guid());
}

GGML_BACKEND_DL_IMPL(ggml_backend_kiln_reg)
