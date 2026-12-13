#include "llama-embed-train.h"

#include <cassert>

ggml_tensor * llama_embd_infonce_loss(
        ggml_context * ctx,
        ggml_tensor  * t_embd,
        int32_t n_seq_max,
        int32_t n_q_max,
        int32_t n_c_max,
        float   temperature,
        llama_embd_loss_inputs * out_inputs) {
    assert(t_embd->type == GGML_TYPE_F32);
    assert(ggml_is_matrix(t_embd)); // 2D required for get_rows backward (ggml.c:7301)

    const int64_t n_embd = t_embd->ne[0];

    ggml_tensor * pool_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seq_max);
    ggml_set_input(pool_idx);
    ggml_set_name(pool_idx, "embd_pool_idx");

    // [n_embd, n_seq_max] — pooled last-token hidden states
    ggml_tensor * pooled = ggml_get_rows(ctx, t_embd, pool_idx);

    // rms_norm is a uniformly-scaled L2 normalize: rms_norm(x) = x*sqrt(n)/||x||.
    // Cosine similarity is invariant to the uniform scale; the sqrt(n)*sqrt(n)=n_embd
    // factor is folded into the temperature scale below. rms_norm backward has CUDA
    // (RMS_NORM_BACK); l2_norm backward does not — this keeps training fully on GPU.
    ggml_tensor * normed = ggml_rms_norm(ctx, pooled, 1e-6f);
    ggml_set_output(normed);
    ggml_set_name(normed, "embd_normed");

    ggml_tensor * query_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_q_max);
    ggml_set_input(query_idx);
    ggml_set_name(query_idx, "embd_query_idx");

    ggml_tensor * cand_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_c_max);
    ggml_set_input(cand_idx);
    ggml_set_name(cand_idx, "embd_cand_idx");

    ggml_tensor * q = ggml_get_rows(ctx, normed, query_idx); // [n_embd, n_q_max]
    ggml_tensor * c = ggml_get_rows(ctx, normed, cand_idx);  // [n_embd, n_c_max]

    // sim[c][q] = dot(cand_c, query_q); ggml_mul_mat(A,B) = A^T B in math terms:
    // result ne = [n_c_max, n_q_max]
    ggml_tensor * sim = ggml_mul_mat(ctx, c, q);
    sim = ggml_scale(ctx, sim, 1.0f / (temperature * (float) n_embd));

    ggml_tensor * sim_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_c_max, n_q_max);
    ggml_set_input(sim_mask);
    ggml_set_name(sim_mask, "embd_sim_mask");
    sim = ggml_add(ctx, sim, sim_mask);

    ggml_tensor * labels = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_c_max, n_q_max);
    ggml_set_input(labels);
    ggml_set_name(labels, "embd_labels");

    // Fused CE (softmax+log+NLL): scalar out, CUDA fwd+bwd. All-zero label
    // columns (padded query slots) contribute exactly 0 loss and 0 gradient.
    ggml_tensor * loss = ggml_cross_entropy_loss(ctx, sim, labels);
    ggml_set_name(loss, "embd_infonce_loss");

    if (out_inputs) {
        out_inputs->pool_idx  = pool_idx;
        out_inputs->query_idx = query_idx;
        out_inputs->cand_idx  = cand_idx;
        out_inputs->labels    = labels;
        out_inputs->sim_mask  = sim_mask;
    }
    return loss;
}
