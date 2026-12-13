#include "llama-embed-train.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// Train a raw [n_embd, n_tokens] parameter matrix so that the query row moves
// toward its positive and away from its negative. Uses the same ggml_opt
// non-static prepare_alloc/alloc/eval flow as chronos (llama-chronos-train.cpp:591-716).
int main() {
    const int n_embd = 8, n_tokens = 3;              // token i == seq i, pool_idx identity
    const int n_seq_max = 3, n_q_max = 1, n_c_max = 2;
    const float temperature = 0.05f;

    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_sched_t sched = ggml_backend_sched_new(&backend, &buft, 1, 2048, false, true);

    ggml_init_params ip = { ggml_tensor_overhead()*1024 + ggml_graph_overhead(), nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_param(embd);   // trainable
    ggml_set_name(embd, "embd_param");

    llama_embd_loss_inputs li;
    ggml_tensor * loss = llama_embd_infonce_loss(ctx, embd, n_seq_max, n_q_max, n_c_max, temperature, &li);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, /*grads*/ true);
    ggml_build_forward_expand(gf, loss);

    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
    op.optimizer      = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    op.max_graph_size = ggml_graph_size(gf);
    ggml_opt_context_t opt = ggml_opt_init(op);

    ggml_opt_prepare_alloc(opt, ctx, gf, embd, loss);
    ggml_opt_set_reuse_graphs(opt, true);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> embd_init(n_embd*n_tokens);
    for (auto & v : embd_init) v = nd(rng);

    const int32_t pool_idx_data [3] = { 0, 1, 2 };
    const int32_t query_idx_data[1] = { 0 };
    const int32_t cand_idx_data [2] = { 1, 2 };
    const float   labels_data   [2] = { 1, 0 };     // cand 0 (token 1) is the positive
    const float   sim_mask_data [2] = { 0, 0 };

    float first_loss = -1.0f, last_loss = -1.0f;
    bool  params_uploaded = false;
    for (int step = 0; step < 200; step++) {
        ggml_opt_alloc(opt, /*backward*/ true);
        if (!params_uploaded) {
            // params keep their values across steps once uploaded
            ggml_backend_tensor_set(embd, embd_init.data(), 0, ggml_nbytes(embd));
            params_uploaded = true;
        }
        ggml_backend_tensor_set(li.pool_idx,  pool_idx_data,  0, ggml_nbytes(li.pool_idx));
        ggml_backend_tensor_set(li.query_idx, query_idx_data, 0, ggml_nbytes(li.query_idx));
        ggml_backend_tensor_set(li.cand_idx,  cand_idx_data,  0, ggml_nbytes(li.cand_idx));
        ggml_backend_tensor_set(li.labels,    labels_data,    0, ggml_nbytes(li.labels));
        ggml_backend_tensor_set(li.sim_mask,  sim_mask_data,  0, ggml_nbytes(li.sim_mask));

        ggml_opt_result_t res = ggml_opt_result_init();
        ggml_opt_eval(opt, res);
        double l, unc;
        ggml_opt_result_loss(res, &l, &unc);
        ggml_opt_result_free(res);
        if (step == 0) first_loss = (float) l;
        last_loss = (float) l;
        if (!std::isfinite(l)) { fprintf(stderr, "FAIL: non-finite loss at step %d\n", step); return 1; }
    }

    if (!(last_loss < first_loss * 0.1f)) {
        fprintf(stderr, "FAIL: loss did not drop 10x (first=%g last=%g) — gradients not flowing\n",
                first_loss, last_loss);
        return 1;
    }
    printf("OK test-embed-infonce-grad (first=%g last=%g)\n", first_loss, last_loss);
    return 0;
}
