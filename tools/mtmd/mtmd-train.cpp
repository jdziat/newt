#include "mtmd-subcontext.h"
#include "mtmd-graph.h"
#include "mtmd-impl.h"

#include "src/llama-adapter.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static void mtmd_train_cpu_set_n_threads(ggml_backend_t backend_cpu, int n_threads) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend_cpu);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg) {
        auto fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (fn) {
            fn(backend_cpu, n_threads);
        }
    }
}

static bool mtmd_tensor_read_f32(const ggml_tensor * t, std::vector<float> & out) {
    const size_t n = (size_t) ggml_nelements(t);
    out.resize(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
        return true;
    }
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n);
        ggml_backend_tensor_get(t, tmp.data(), 0, n * sizeof(ggml_fp16_t));
        for (size_t i = 0; i < n; i++) {
            out[i] = ggml_fp16_to_fp32(tmp[i]);
        }
        return true;
    }
    if (t->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> tmp(n);
        ggml_backend_tensor_get(t, tmp.data(), 0, n * sizeof(ggml_bf16_t));
        for (size_t i = 0; i < n; i++) {
            out[i] = ggml_bf16_to_fp32(tmp[i]);
        }
        return true;
    }
    return false;
}

static bool mtmd_tensor_write_f32(ggml_tensor * t, const std::vector<float> & in) {
    const size_t n = (size_t) ggml_nelements(t);
    if (in.size() != n) {
        return false;
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, in.data(), 0, n * sizeof(float));
        return true;
    }
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n);
        for (size_t i = 0; i < n; i++) {
            tmp[i] = ggml_fp32_to_fp16(in[i]);
        }
        ggml_backend_tensor_set(t, tmp.data(), 0, n * sizeof(ggml_fp16_t));
        return true;
    }
    if (t->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> tmp(n);
        for (size_t i = 0; i < n; i++) {
            tmp[i] = ggml_fp32_to_bf16(in[i]);
        }
        ggml_backend_tensor_set(t, tmp.data(), 0, n * sizeof(ggml_bf16_t));
        return true;
    }
    return false;
}

void mtmd_subcontext::set_lora(llama_adapter_lora * lora_in, float scale) {
    lora = lora_in;
    lora_scale = scale;
}

llama_adapter_lora * mtmd_subcontext::get_lora() const {
    return lora;
}

llama_adapter_lora * mtmd_subcontext::adapter_lora_create(
        int rank,
        float alpha,
        const char ** target_modules,
        int n_target_modules,
        ggml_backend_buffer_type_t buft) {
    LOG_INF("%s: creating vision LoRA adapter with rank=%d, alpha=%.1f\n", __func__, rank, alpha);

    if (rank <= 0) {
        LOG_ERR("%s: rank must be positive, got %d\n", __func__, rank);
        return nullptr;
    }

    auto * adapter = new llama_adapter_lora(nullptr);
    adapter->alpha = (alpha <= 0.0f) ? (float) rank : alpha;

    ggml_backend_buffer_type_t alloc_buft = buft;
    if (!alloc_buft) {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            LOG_ERR("%s: no CPU backend found\n", __func__);
            delete adapter;
            return nullptr;
        }
        alloc_buft = ggml_backend_dev_buffer_type(cpu_dev);
    }

    std::vector<ggml_tensor *> all_tensors;
    for (int il = 0; il < (int) model.layers.size(); il++) {
        const auto & layer = model.layers[il];
        if (layer.q_w)       all_tensors.push_back(layer.q_w);
        if (layer.k_w)       all_tensors.push_back(layer.k_w);
        if (layer.v_w)       all_tensors.push_back(layer.v_w);
        if (layer.o_w)       all_tensors.push_back(layer.o_w);
        if (layer.qkv_w)     all_tensors.push_back(layer.qkv_w);
        if (layer.ff_up_w)   all_tensors.push_back(layer.ff_up_w);
        if (layer.ff_gate_w) all_tensors.push_back(layer.ff_gate_w);
        if (layer.ff_down_w) all_tensors.push_back(layer.ff_down_w);
    }

    // Filter by dot-delimited segment so "attn_q" does not match "attn_qkv".
    std::vector<std::pair<std::string, ggml_tensor *>> targets;
    for (auto * tensor : all_tensors) {
        if (ggml_n_dims(tensor) < 2) {
            continue;
        }

        std::string name(tensor->name);
        if (target_modules != nullptr && n_target_modules > 0) {
            bool matched = false;
            for (int i = 0; i < n_target_modules; i++) {
                std::string needle = std::string(".") + target_modules[i] + ".";
                if (name.find(needle) != std::string::npos) {
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                continue;
            }
        } else {
            if (tensor->ne[1] <= 1) {
                continue;
            }
            if (name.find("weight") == std::string::npos) {
                continue;
            }
            if (name.find("norm") != std::string::npos || name.find("embd") != std::string::npos) {
                continue;
            }
        }
        targets.push_back({name, tensor});
    }

    if (targets.empty()) {
        LOG_WRN("%s: no matching tensors found for vision LoRA\n", __func__);
        delete adapter;
        return nullptr;
    }

    const size_t n_lora_tensors = targets.size() * 2;
    ggml_init_params lora_params = {
        /*.mem_size   =*/ n_lora_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * lora_ctx = ggml_init(lora_params);
    if (!lora_ctx) {
        LOG_ERR("%s: failed to allocate ggml context for vision LoRA tensors\n", __func__);
        delete adapter;
        return nullptr;
    }
    adapter->ctxs.emplace_back(lora_ctx);

    for (const auto & it : targets) {
        const std::string & name = it.first;
        ggml_tensor * base_tensor = it.second;

        ggml_tensor * tensor_a = ggml_new_tensor_2d(lora_ctx, GGML_TYPE_F32, base_tensor->ne[0], rank);
        ggml_set_name(tensor_a, (name + ".lora_a").c_str());

        ggml_tensor * tensor_b = ggml_new_tensor_2d(lora_ctx, GGML_TYPE_F32, rank, base_tensor->ne[1]);
        ggml_set_name(tensor_b, (name + ".lora_b").c_str());

        adapter->ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    ggml_backend_buffer_t lora_buf = ggml_backend_alloc_ctx_tensors_from_buft(lora_ctx, alloc_buft);
    if (!lora_buf) {
        LOG_ERR("%s: failed to allocate buffer for vision LoRA tensors\n", __func__);
        delete adapter;
        return nullptr;
    }
    adapter->bufs.emplace_back(lora_buf);

    // Initialize A with Kaiming uniform and B with zeros.
    {
        std::mt19937 rng(42);
        const float bound = 1.0f / sqrtf((float) rank);
        std::uniform_real_distribution<float> dist(-bound, bound);

        for (const auto & it : adapter->ab_map) {
            ggml_tensor * a = it.second.a;
            ggml_tensor * b = it.second.b;

            {
                const size_t n_elem = (size_t) ggml_nelements(a);
                std::vector<float> data(n_elem);
                for (size_t i = 0; i < n_elem; i++) {
                    data[i] = dist(rng);
                }
                ggml_backend_tensor_set(a, data.data(), 0, n_elem * sizeof(float));
            }

            {
                const size_t n_elem = (size_t) ggml_nelements(b);
                std::vector<float> data(n_elem, 0.0f);
                ggml_backend_tensor_set(b, data.data(), 0, n_elem * sizeof(float));
            }
        }
    }

    LOG_INF("%s: created %zu vision LoRA pairs (rank=%d, alpha=%.1f)\n",
            __func__, adapter->ab_map.size(), rank, adapter->alpha);

    return adapter;
}

bool mtmd_subcontext::backward_lora_step(
        int n_threads,
        const mtmd_image_f32 & img,
        const float * embd_grad,
        int n_output_tokens,
        float learning_rate) {
    if (!lora || !embd_grad) {
        return false;
    }

    mtmd_image_f32_batch imgs;
    imgs.is_audio = false;
    imgs.entries.push_back(img);

    if (!is_allocated) {
        warmup(imgs);
    }

    if (!sched_train) {
        sched_train.reset(ggml_backend_sched_new(
            backends.ptrs.data(), backends.bufts.data(), backends.ptrs.size(),
            (size_t) max_nodes * 4, false, true));
    }

    struct train_guard {
        mtmd_subcontext * self;
        ~train_guard() {
            self->is_training = false;
            if (self->lora) {
                for (auto & [name, lw] : self->lora->ab_map) {
                    lw.a->flags &= ~GGML_TENSOR_FLAG_PARAM;
                    lw.b->flags &= ~GGML_TENSOR_FLAG_PARAM;
                }
            }
        }
    } guard{this};

    // Mark LoRA parameters before graph build so ggml visits them as nodes, not leafs.
    for (auto & [name, lw] : lora->ab_map) {
        lw.a->flags |= GGML_TENSOR_FLAG_PARAM;
        lw.b->flags |= GGML_TENSOR_FLAG_PARAM;
    }

    is_training = true;

    mtmd_subctx_encode_params enc_params;
    enc_params.n_threads = n_threads;
    enc_params.imgs = &imgs;

    auto builder = mtmd_get_graph_builder(this, imgs, &enc_params);
    ggml_cgraph * gf = builder->build();
    ggml_tensor * output = ggml_graph_node(gf, -1);

    const int64_t n_embd_out   = output->ne[0];
    const int64_t n_tokens_out = output->ne[1];
    if (n_tokens_out != (int64_t) n_output_tokens) {
        LOG_ERR("%s: output token count mismatch: graph has %lld, expected %d\n",
                __func__, (long long) n_tokens_out, n_output_tokens);
        return false;
    }

    // Proxy loss: L = sum(output * embd_grad), so dL/d(output) = embd_grad.
    ggml_tensor * grad_inp = ggml_new_tensor_2d(builder->ctx0, GGML_TYPE_F32, n_embd_out, n_tokens_out);
    ggml_set_name(grad_inp, "embd_grad");
    ggml_set_input(grad_inp);

    ggml_tensor * product = ggml_mul(builder->ctx0, output, grad_inp);
    ggml_set_name(product, "proxy_product");
    ggml_tensor * loss = ggml_sum(builder->ctx0, product);
    ggml_set_name(loss, "proxy_loss");
    loss->flags |= GGML_TENSOR_FLAG_LOSS;

    ggml_build_forward_expand(gf, loss);

    const int n_nodes = ggml_graph_n_nodes(gf);
    std::vector<ggml_tensor *> grad_accs(n_nodes, nullptr);
    int n_param_nodes = 0;
    for (int i = 0; i < n_nodes; i++) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_PARAM) {
            ggml_tensor * ga = ggml_new_tensor(builder->ctx0, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
            ggml_set_name(ga, (std::string(node->name) + "_grad").c_str());
            ga->flags |= GGML_TENSOR_FLAG_OUTPUT;
            grad_accs[i] = ga;
            n_param_nodes++;
        } else if (node->flags & GGML_TENSOR_FLAG_LOSS) {
            ggml_tensor * ga = ggml_new_tensor(builder->ctx0, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
            ggml_set_name(ga, "proxy_loss_grad");
            grad_accs[i] = ga;
        }
    }

    if (n_param_nodes == 0) {
        LOG_ERR("%s: no LoRA parameters present in forward graph\n", __func__);
        return false;
    }

    ggml_build_backward_expand(builder->ctx0, gf, grad_accs.data(), GGML_TYPE_F32, nullptr);

    ggml_backend_sched_reset(sched_train.get());
    if (!ggml_backend_sched_alloc_graph(sched_train.get(), gf)) {
        LOG_ERR("%s: graph allocation failed\n", __func__);
        return false;
    }

    if (!set_graph_inputs(gf, imgs, &enc_params)) {
        LOG_ERR("%s: failed to set graph inputs\n", __func__);
        return false;
    }

    ggml_backend_tensor_set(grad_inp, embd_grad, 0,
                            (size_t) n_tokens_out * (size_t) n_embd_out * sizeof(float));

    ggml_graph_reset(gf);

    mtmd_train_cpu_set_n_threads(backends.backend_cpu, n_threads);
    if (backends.backend && backends.backend != backends.backend_cpu) {
        ggml_backend_synchronize(backends.backend);
    }

    auto status = ggml_backend_sched_graph_compute(sched_train.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERR("%s: graph compute failed with error %d\n", __func__, (int) status);
        return false;
    }

    const float max_grad_norm = 1.0f;
    float grad_norm_sq = 0.0f;

    struct lora_grad_pair {
        llama_adapter_lora_weight * lw;
        ggml_tensor * grad_a;
        ggml_tensor * grad_b;
    };
    std::vector<lora_grad_pair> grad_pairs;
    grad_pairs.reserve(lora->ab_map.size());

    for (auto & [name, lw] : lora->ab_map) {
        ggml_tensor * grad_a = ggml_graph_get_grad_acc(gf, lw.a);
        ggml_tensor * grad_b = ggml_graph_get_grad_acc(gf, lw.b);
        if (!grad_a || !grad_b) {
            continue;
        }
        grad_pairs.push_back({&lw, grad_a, grad_b});

        const size_t na = (size_t) ggml_nelements(lw.a);
        const size_t nb = (size_t) ggml_nelements(lw.b);
        std::vector<float> ga(na), gb(nb);
        ggml_backend_tensor_get(grad_a, ga.data(), 0, na * sizeof(float));
        ggml_backend_tensor_get(grad_b, gb.data(), 0, nb * sizeof(float));
        for (size_t i = 0; i < na; i++) { grad_norm_sq += ga[i] * ga[i]; }
        for (size_t i = 0; i < nb; i++) { grad_norm_sq += gb[i] * gb[i]; }
    }

    const float grad_norm = sqrtf(grad_norm_sq);
    const float clip_scale = (grad_norm > max_grad_norm) ? (max_grad_norm / grad_norm) : 1.0f;

    int n_updated = 0;
    const float effective_lr = learning_rate * clip_scale;
    for (auto & gp : grad_pairs) {
        const size_t na = (size_t) ggml_nelements(gp.lw->a);
        const size_t nb = (size_t) ggml_nelements(gp.lw->b);
        std::vector<float> ga(na), gb(nb), pa(na), pb(nb);

        ggml_backend_tensor_get(gp.grad_a, ga.data(), 0, na * sizeof(float));
        ggml_backend_tensor_get(gp.grad_b, gb.data(), 0, nb * sizeof(float));
        ggml_backend_tensor_get(gp.lw->a,  pa.data(), 0, na * sizeof(float));
        ggml_backend_tensor_get(gp.lw->b,  pb.data(), 0, nb * sizeof(float));

        for (size_t i = 0; i < na; i++) { pa[i] -= effective_lr * ga[i]; }
        for (size_t i = 0; i < nb; i++) { pb[i] -= effective_lr * gb[i]; }

        ggml_backend_tensor_set(gp.lw->a, pa.data(), 0, na * sizeof(float));
        ggml_backend_tensor_set(gp.lw->b, pb.data(), 0, nb * sizeof(float));
        n_updated++;
    }

    LOG_DBG("%s: updated %d/%zu LoRA pairs (lr=%.2e)\n",
            __func__, n_updated, lora->ab_map.size(), (double) learning_rate);

    return true;
}

bool mtmd_subcontext::backward_full_step(
        int n_threads,
        const mtmd_image_f32 & img,
        const float * embd_grad,
        int n_output_tokens,
        float learning_rate) {
    if (!embd_grad) {
        return false;
    }

    mtmd_image_f32_batch imgs;
    imgs.is_audio = false;
    imgs.entries.push_back(img);

    if (!is_allocated) {
        warmup(imgs);
    }

    if (!sched_train) {
        sched_train.reset(ggml_backend_sched_new(
            backends.ptrs.data(), backends.bufts.data(), backends.ptrs.size(),
            (size_t) max_nodes * 4, false, true));
    }

    std::vector<ggml_tensor *> param_tensors;
    std::unordered_set<ggml_tensor *> seen;

    struct train_guard {
        mtmd_subcontext * self;
        std::vector<ggml_tensor *> * params;
        ~train_guard() {
            self->is_training = false;
            for (auto * t : *params) {
                t->flags &= ~GGML_TENSOR_FLAG_PARAM;
            }
        }
    } guard{this, &param_tensors};

    auto mark_param = [&](ggml_tensor * t) {
        if (!t || !seen.insert(t).second) {
            return;
        }
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
            return;
        }
        t->flags |= GGML_TENSOR_FLAG_PARAM;
        param_tensors.push_back(t);
    };

    // Embeddings
    mark_param(model.class_embedding);
    mark_param(model.patch_embeddings_0);
    mark_param(model.patch_embeddings_1);
    mark_param(model.patch_bias);
    mark_param(model.position_embeddings);
    mark_param(model.norm_embd_w);
    mark_param(model.norm_embd_b);

    // Pre/post layer norms
    mark_param(model.pre_ln_w);
    mark_param(model.pre_ln_b);
    mark_param(model.post_ln_w);
    mark_param(model.post_ln_b);

    // Projection / multimodal connector
    mark_param(model.mm_fc_w);
    mark_param(model.mm_fc_b);
    mark_param(model.mm_0_w);
    mark_param(model.mm_0_b);
    mark_param(model.mm_1_w);
    mark_param(model.mm_1_b);
    mark_param(model.mm_2_w);
    mark_param(model.mm_2_b);
    mark_param(model.mm_3_w);
    mark_param(model.mm_3_b);
    mark_param(model.mm_4_w);
    mark_param(model.mm_4_b);
    mark_param(model.mm_ffn_up_w);
    mark_param(model.mm_ffn_up_b);
    mark_param(model.mm_ffn_gate_w);
    mark_param(model.mm_ffn_gate_b);
    mark_param(model.mm_ffn_down_w);
    mark_param(model.mm_ffn_down_b);
    mark_param(model.mm_post_norm_w);
    mark_param(model.mm_post_norm_b);
    mark_param(model.mm_input_norm_w);
    mark_param(model.mm_input_norm_b);
    mark_param(model.mm_input_proj_w);
    mark_param(model.mm_soft_emb_norm_w);

    // Per-layer weights
    for (const auto & layer : model.layers) {
        mark_param(layer.k_w);
        mark_param(layer.k_b);
        mark_param(layer.q_w);
        mark_param(layer.q_b);
        mark_param(layer.v_w);
        mark_param(layer.v_b);
        mark_param(layer.qkv_w);
        mark_param(layer.qkv_b);
        mark_param(layer.o_w);
        mark_param(layer.o_b);
        mark_param(layer.k_norm);
        mark_param(layer.q_norm);
        mark_param(layer.k_norm_b);
        mark_param(layer.q_norm_b);
        mark_param(layer.attn_post_norm_w);

        mark_param(layer.ln_1_w);
        mark_param(layer.ln_1_b);

        mark_param(layer.ff_up_w);
        mark_param(layer.ff_up_b);
        mark_param(layer.ff_gate_w);
        mark_param(layer.ff_gate_b);
        mark_param(layer.ff_down_w);
        mark_param(layer.ff_down_b);

        mark_param(layer.ln_2_w);
        mark_param(layer.ln_2_b);
        mark_param(layer.ff_post_norm_w);

        mark_param(layer.ls_1_w);
        mark_param(layer.ls_2_w);
        mark_param(layer.ls_out_w);

        mark_param(layer.deepstack_norm_w);
        mark_param(layer.deepstack_norm_b);
        mark_param(layer.deepstack_fc1_w);
        mark_param(layer.deepstack_fc1_b);
        mark_param(layer.deepstack_fc2_w);
        mark_param(layer.deepstack_fc2_b);
    }

    is_training = true;

    mtmd_subctx_encode_params enc_params;
    enc_params.n_threads = n_threads;
    enc_params.imgs = &imgs;

    auto builder = mtmd_get_graph_builder(this, imgs, &enc_params);
    ggml_cgraph * gf = builder->build();
    ggml_tensor * output = ggml_graph_node(gf, -1);

    const int64_t n_embd_out   = output->ne[0];
    const int64_t n_tokens_out = output->ne[1];
    if (n_tokens_out != (int64_t) n_output_tokens) {
        LOG_ERR("%s: output token count mismatch: graph has %lld, expected %d\n",
                __func__, (long long) n_tokens_out, n_output_tokens);
        return false;
    }

    ggml_tensor * grad_inp = ggml_new_tensor_2d(builder->ctx0, GGML_TYPE_F32, n_embd_out, n_tokens_out);
    ggml_set_name(grad_inp, "embd_grad");
    ggml_set_input(grad_inp);

    ggml_tensor * product = ggml_mul(builder->ctx0, output, grad_inp);
    ggml_set_name(product, "proxy_product");
    ggml_tensor * loss = ggml_sum(builder->ctx0, product);
    ggml_set_name(loss, "proxy_loss");
    loss->flags |= GGML_TENSOR_FLAG_LOSS;

    ggml_build_forward_expand(gf, loss);

    const int n_nodes = ggml_graph_n_nodes(gf);
    std::vector<ggml_tensor *> grad_accs(n_nodes, nullptr);
    int n_param_nodes = 0;
    for (int i = 0; i < n_nodes; i++) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_PARAM) {
            ggml_tensor * ga = ggml_new_tensor(builder->ctx0, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
            ggml_set_name(ga, (std::string(node->name) + "_grad").c_str());
            ga->flags |= GGML_TENSOR_FLAG_OUTPUT;
            grad_accs[i] = ga;
            n_param_nodes++;
        } else if (node->flags & GGML_TENSOR_FLAG_LOSS) {
            ggml_tensor * ga = ggml_new_tensor(builder->ctx0, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
            ggml_set_name(ga, "proxy_loss_grad");
            grad_accs[i] = ga;
        }
    }

    if (n_param_nodes == 0) {
        LOG_ERR("%s: no trainable parameters present in forward graph\n", __func__);
        return false;
    }

    ggml_build_backward_expand(builder->ctx0, gf, grad_accs.data(), GGML_TYPE_F32, nullptr);

    ggml_backend_sched_reset(sched_train.get());
    if (!ggml_backend_sched_alloc_graph(sched_train.get(), gf)) {
        LOG_ERR("%s: graph allocation failed\n", __func__);
        return false;
    }

    if (!set_graph_inputs(gf, imgs, &enc_params)) {
        LOG_ERR("%s: failed to set graph inputs\n", __func__);
        return false;
    }

    ggml_backend_tensor_set(grad_inp, embd_grad, 0,
                            (size_t) n_tokens_out * (size_t) n_embd_out * sizeof(float));

    ggml_graph_reset(gf);

    mtmd_train_cpu_set_n_threads(backends.backend_cpu, n_threads);
    if (backends.backend && backends.backend != backends.backend_cpu) {
        ggml_backend_synchronize(backends.backend);
    }

    auto status = ggml_backend_sched_graph_compute(sched_train.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERR("%s: graph compute failed with error %d\n", __func__, (int) status);
        return false;
    }

    if (!ft_adamw) {
        ft_adamw = std::make_unique<adamw_state>();
    }
    ft_adamw->step++;

    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float eps = 1e-8f;
    const float weight_decay = 0.01f;
    const int64_t step = ft_adamw->step;
    const float bc1 = 1.0f - powf(beta1, (float) step);
    const float bc2 = 1.0f - powf(beta2, (float) step);

    const float max_grad_norm = 1.0f;
    float grad_norm_sq = 0.0f;

    struct param_grad_info {
        ggml_tensor * param;
        ggml_tensor * grad_acc;
    };
    std::vector<param_grad_info> grad_infos;
    grad_infos.reserve(param_tensors.size());

    for (auto * param : param_tensors) {
        ggml_tensor * grad_acc = ggml_graph_get_grad_acc(gf, param);
        if (!grad_acc) {
            continue;
        }
        grad_infos.push_back({param, grad_acc});

        const size_t n = (size_t) ggml_nelements(param);
        std::vector<float> g(n);
        ggml_backend_tensor_get(grad_acc, g.data(), 0, n * sizeof(float));
        for (size_t i = 0; i < n; i++) {
            grad_norm_sq += g[i] * g[i];
        }
    }

    const float grad_norm = sqrtf(grad_norm_sq);
    const float clip_scale = (grad_norm > max_grad_norm) ? (max_grad_norm / grad_norm) : 1.0f;

    int n_updated = 0;
    for (auto & gi : grad_infos) {
        const size_t n = (size_t) ggml_nelements(gi.param);
        const std::string name(gi.param->name);

        auto & m = ft_adamw->m[name];
        auto & v = ft_adamw->v[name];
        if (m.empty()) { m.resize(n, 0.0f); }
        if (v.empty()) { v.resize(n, 0.0f); }

        std::vector<float> g(n), p;
        ggml_backend_tensor_get(gi.grad_acc, g.data(), 0, n * sizeof(float));
        if (!mtmd_tensor_read_f32(gi.param, p)) {
            continue;
        }

        const bool is_bias = (name.find("bias") != std::string::npos) ||
                             (name.find("_b") != std::string::npos && name.find("_bn") == std::string::npos);

        for (size_t i = 0; i < n; i++) {
            const float gi_val = g[i] * clip_scale;
            m[i] = beta1 * m[i] + (1.0f - beta1) * gi_val;
            v[i] = beta2 * v[i] + (1.0f - beta2) * gi_val * gi_val;
            const float m_hat = m[i] / bc1;
            const float v_hat = v[i] / bc2;
            float update = m_hat / (sqrtf(v_hat) + eps);
            if (!is_bias) {
                update += weight_decay * p[i];
            }
            p[i] -= learning_rate * update;
        }

        mtmd_tensor_write_f32(gi.param, p);
        n_updated++;
    }

    LOG_DBG("%s: updated %d/%zu parameters via AdamW (lr=%.2e, step=%lld)\n",
            __func__, n_updated, param_tensors.size(), (double) learning_rate, (long long) step);

    return true;
}

bool mtmd_subcontext::adapter_lora_save(const char * path) const {
    if (!path) {
        LOG_ERR("%s: invalid path\n", __func__);
        return false;
    }

    const llama_adapter_lora * adapter = lora;
    if (!adapter) {
        LOG_ERR("%s: no LoRA adapter set on vision context\n", __func__);
        return false;
    }

    LOG_INF("%s: saving vision LoRA adapter to '%s' ...\n", __func__, path);

    gguf_context * ctx_gguf = gguf_init_empty();
    if (!ctx_gguf) {
        LOG_ERR("%s: failed to create GGUF context\n", __func__);
        return false;
    }

    gguf_set_val_str(ctx_gguf, "general.type", "adapter");
    gguf_set_val_str(ctx_gguf, "general.architecture", "clip");
    gguf_set_val_str(ctx_gguf, "adapter.type", "lora");
    gguf_set_val_f32(ctx_gguf, "adapter.lora.alpha", adapter->alpha);

    auto it_ptype = PROJECTOR_TYPE_NAMES.find(model.proj_type);
    if (it_ptype != PROJECTOR_TYPE_NAMES.end()) {
        gguf_set_val_str(ctx_gguf, "clip.projector_type", it_ptype->second.c_str());
    }

    const size_t n_tensors = adapter->ab_map.size() * 2;
    ggml_init_params params = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_ggml = ggml_init(params);
    if (!ctx_ggml) {
        LOG_ERR("%s: failed to allocate ggml context\n", __func__);
        gguf_free(ctx_gguf);
        return false;
    }

    std::vector<std::vector<uint8_t>> tensor_data_bufs;
    tensor_data_bufs.reserve(n_tensors);

    for (const auto & it : adapter->ab_map) {
        const std::string & base_name = it.first;
        const llama_adapter_lora_weight & w = it.second;

        ggml_tensor * tensors[2] = { w.a, w.b };
        const char * suffixes[2] = { ".lora_a", ".lora_b" };

        for (int i = 0; i < 2; i++) {
            ggml_tensor * src = tensors[i];
            if (!src) {
                LOG_ERR("%s: missing lora_%c tensor for '%s'\n", __func__, (i == 0 ? 'a' : 'b'), base_name.c_str());
                ggml_free(ctx_ggml);
                gguf_free(ctx_gguf);
                return false;
            }

            ggml_tensor * t = ggml_dup_tensor(ctx_ggml, src);
            std::string tensor_name = base_name + suffixes[i];
            ggml_set_name(t, tensor_name.c_str());

            const size_t nbytes = ggml_nbytes(src);
            tensor_data_bufs.emplace_back(nbytes);
            ggml_backend_tensor_get(src, tensor_data_bufs.back().data(), 0, nbytes);

            gguf_add_tensor(ctx_gguf, t);
            gguf_set_tensor_data(ctx_gguf, tensor_name.c_str(), tensor_data_bufs.back().data());
        }
    }

    bool ok = gguf_write_to_file(ctx_gguf, path, false);

    ggml_free(ctx_ggml);
    gguf_free(ctx_gguf);

    if (ok) {
        LOG_INF("%s: saved %zu vision LoRA pairs to '%s'\n", __func__, adapter->ab_map.size(), path);
    } else {
        LOG_ERR("%s: failed to write '%s'\n", __func__, path);
    }

    return ok;
}

llama_adapter_lora * mtmd_subcontext::adapter_lora_load(const char * path, float scale) {
    if (!path) {
        LOG_ERR("%s: invalid path\n", __func__);
        return nullptr;
    }

    LOG_INF("%s: loading vision LoRA adapter from '%s' ...\n", __func__, path);

    ggml_context * ctx_meta = nullptr;
    gguf_init_params meta_params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ &ctx_meta,
    };
    gguf_context * ctx_gguf = gguf_init_from_file(path, meta_params);
    if (!ctx_gguf) {
        LOG_ERR("%s: failed to open '%s'\n", __func__, path);
        return nullptr;
    }

    auto get_kv_str = [&](const char * key) -> std::string {
        int id = gguf_find_key(ctx_gguf, key);
        return id < 0 ? "" : std::string(gguf_get_val_str(ctx_gguf, id));
    };
    auto get_kv_f32 = [&](const char * key) -> float {
        int id = gguf_find_key(ctx_gguf, key);
        return id < 0 ? 0.0f : gguf_get_val_f32(ctx_gguf, id);
    };

    auto general_type = get_kv_str("general.type");
    if (general_type != "adapter") {
        LOG_ERR("%s: expected general.type 'adapter', got '%s'\n", __func__, general_type.c_str());
        ggml_free(ctx_meta);
        gguf_free(ctx_gguf);
        return nullptr;
    }

    auto arch = get_kv_str("general.architecture");
    if (arch != "clip") {
        LOG_WRN("%s: expected architecture 'clip', got '%s' (continuing anyway)\n", __func__, arch.c_str());
    }

    auto adapter_type = get_kv_str("adapter.type");
    if (adapter_type != "lora") {
        LOG_ERR("%s: expected adapter.type 'lora', got '%s'\n", __func__, adapter_type.c_str());
        ggml_free(ctx_meta);
        gguf_free(ctx_gguf);
        return nullptr;
    }

    float alpha = get_kv_f32("adapter.lora.alpha");

    std::unordered_map<std::string, ggml_tensor *> model_tensors;
    for (int il = 0; il < (int) model.layers.size(); il++) {
        const auto & layer = model.layers[il];
        ggml_tensor * layer_tensors[] = {
            layer.q_w, layer.k_w, layer.v_w, layer.o_w, layer.qkv_w,
            layer.ff_up_w, layer.ff_gate_w, layer.ff_down_w,
        };
        for (auto * t : layer_tensors) {
            if (t && t->name[0] != '\0') {
                model_tensors[std::string(t->name)] = t;
            }
        }
    }

    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx_meta); cur; cur = ggml_get_next_tensor(ctx_meta, cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            std::string base = name.substr(0, name.size() - 7);
            if (ab_map.find(base) == ab_map.end()) {
                ab_map[base] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[base].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            std::string base = name.substr(0, name.size() - 7);
            if (ab_map.find(base) == ab_map.end()) {
                ab_map[base] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[base].b = cur;
            }
        } else {
            LOG_WRN("%s: ignoring tensor '%s' with unexpected suffix\n", __func__, name.c_str());
        }
    }

    if (ab_map.empty()) {
        LOG_ERR("%s: no LoRA tensor pairs found in '%s'\n", __func__, path);
        ggml_free(ctx_meta);
        gguf_free(ctx_gguf);
        return nullptr;
    }

    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        LOG_ERR("%s: no CPU backend found\n", __func__);
        ggml_free(ctx_meta);
        gguf_free(ctx_gguf);
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(cpu_dev);

    auto * adapter = new llama_adapter_lora(nullptr);
    adapter->alpha = alpha;

    const size_t n_lora_tensors = ab_map.size() * 2;
    ggml_init_params lora_params = {
        /*.mem_size   =*/ n_lora_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * lora_ctx = ggml_init(lora_params);
    if (!lora_ctx) {
        LOG_ERR("%s: failed to allocate ggml context\n", __func__);
        delete adapter;
        ggml_free(ctx_meta);
        gguf_free(ctx_gguf);
        return nullptr;
    }
    adapter->ctxs.emplace_back(lora_ctx);

    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;

        if (!w.a || !w.b) {
            LOG_ERR("%s: LoRA tensor pair for '%s' is missing one component\n", __func__, name.c_str());
            delete adapter;
            ggml_free(ctx_meta);
            gguf_free(ctx_gguf);
            return nullptr;
        }

        auto base_it = model_tensors.find(name);
        if (base_it != model_tensors.end()) {
            ggml_tensor * base = base_it->second;
            if (base->ne[0] != w.a->ne[0] || base->ne[1] != w.b->ne[1]) {
                LOG_ERR("%s: shape mismatch for '%s': base=[%lld,%lld], a=[%lld,%lld], b=[%lld,%lld]\n",
                        __func__, name.c_str(),
                        (long long) base->ne[0], (long long) base->ne[1],
                        (long long) w.a->ne[0],  (long long) w.a->ne[1],
                        (long long) w.b->ne[0],  (long long) w.b->ne[1]);
                delete adapter;
                ggml_free(ctx_meta);
                gguf_free(ctx_gguf);
                return nullptr;
            }
        } else {
            LOG_WRN("%s: base tensor '%s' not found in vision model (loading anyway)\n", __func__, name.c_str());
        }

        if (w.a->ne[1] != w.b->ne[0]) {
            LOG_ERR("%s: rank mismatch for '%s': a->ne[1]=%lld != b->ne[0]=%lld\n",
                    __func__, name.c_str(), (long long) w.a->ne[1], (long long) w.b->ne[0]);
            delete adapter;
            ggml_free(ctx_meta);
            gguf_free(ctx_gguf);
            return nullptr;
        }

        ggml_tensor * tensor_a = ggml_dup_tensor(lora_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(lora_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter->ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    ggml_backend_buffer_t lora_buf = ggml_backend_alloc_ctx_tensors_from_buft(lora_ctx, buft);
    if (!lora_buf) {
        LOG_ERR("%s: failed to allocate buffer for LoRA tensors\n", __func__);
        delete adapter;
        ggml_free(ctx_meta);
        gguf_free(ctx_gguf);
        return nullptr;
    }
    adapter->bufs.emplace_back(lora_buf);

    {
        FILE * f = fopen(path, "rb");
        if (!f) {
            LOG_ERR("%s: failed to open '%s' for reading\n", __func__, path);
            delete adapter;
            ggml_free(ctx_meta);
            gguf_free(ctx_gguf);
            return nullptr;
        }

        std::vector<uint8_t> read_buf;
        for (auto & it : adapter->ab_map) {
            auto & orig = ab_map[it.first];
            auto & dev = it.second;

            auto read_tensor = [&](ggml_tensor * orig_t, ggml_tensor * dev_t) {
                int tensor_idx = gguf_find_tensor(ctx_gguf, orig_t->name);
                if (tensor_idx < 0) {
                    LOG_ERR("%s: tensor '%s' not found in GGUF\n", __func__, orig_t->name);
                    return false;
                }
                size_t offs = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, tensor_idx);
                size_t size = ggml_nbytes(orig_t);
                read_buf.resize(size);
                fseek(f, (long) offs, SEEK_SET);
                size_t nread = fread(read_buf.data(), 1, size, f);
                if (nread != size) {
                    LOG_ERR("%s: failed to read tensor '%s' (expected %zu bytes, got %zu)\n",
                            __func__, orig_t->name, size, nread);
                    return false;
                }
                ggml_backend_tensor_set(dev_t, read_buf.data(), 0, size);
                return true;
            };

            if (!read_tensor(orig.a, dev.a) || !read_tensor(orig.b, dev.b)) {
                fclose(f);
                delete adapter;
                ggml_free(ctx_meta);
                gguf_free(ctx_gguf);
                return nullptr;
            }
        }
        fclose(f);
    }

    ggml_free(ctx_meta);
    gguf_free(ctx_gguf);

    set_lora(adapter, scale);

    LOG_INF("%s: loaded %zu vision LoRA pairs (alpha=%.1f) from '%s'\n",
            __func__, adapter->ab_map.size(), adapter->alpha, path);

    return adapter;
}

void mtmd_vision_adapter_lora_free(struct llama_adapter_lora * adapter) {
    delete adapter;
}
