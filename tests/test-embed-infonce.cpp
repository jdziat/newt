#include "llama-embed-train.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// toy setup: n_embd=4, n_tokens=6, 3 sequences whose last tokens are at flat
// indices {1, 3, 5}. seq 0 = query, seq 1 = positive, seq 2 = negative.
// n_seq_max=4, n_q_max=2, n_c_max=3 (one padded slot in each).
int main() {
    const int n_embd = 4, n_tokens = 6;
    const int n_seq_max = 4, n_q_max = 2, n_c_max = 3;
    const float temperature = 0.05f;

    ggml_init_params ip = { /*mem_size*/ 64*1024*1024, /*mem_buffer*/ nullptr, /*no_alloc*/ false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * t_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(t_embd);

    llama_embd_loss_inputs li;
    ggml_tensor * loss = llama_embd_infonce_loss(ctx, t_embd, n_seq_max, n_q_max, n_c_max, temperature, &li);
    if (!loss) { fprintf(stderr, "FAIL: loss tensor is null\n"); return 1; }
    if (ggml_nelements(loss) != 1) { fprintf(stderr, "FAIL: loss not scalar\n"); return 1; }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, loss);

    // fill inputs
    const float embd_data[n_embd*n_tokens] = {
        // token 0..5, each 4 floats (col-major: ne[0]=n_embd fastest)
        0.1f, 0.2f, 0.3f, 0.4f,
        1.0f, 0.5f, -0.5f, 0.2f,   // last of seq 0 (query)
        0.0f, 0.1f, 0.0f, 0.1f,
        0.9f, 0.6f, -0.4f, 0.3f,   // last of seq 1 (positive) — close to query
        0.2f, 0.0f, 0.2f, 0.0f,
        -1.0f, 0.4f, 0.8f, -0.6f,  // last of seq 2 (negative) — far from query
    };
    memcpy(t_embd->data, embd_data, sizeof(embd_data));

    const int32_t pool_idx_data [n_seq_max] = { 1, 3, 5, 0 };      // pad slot -> token 0
    const int32_t query_idx_data[n_q_max]   = { 0, 0 };            // query is pooled row 0; slot 1 padded
    const int32_t cand_idx_data [n_c_max]   = { 1, 2, 0 };         // pos row 1, neg row 2; slot 2 padded
    float labels_data  [n_c_max*n_q_max] = { 1,0,0,  0,0,0 };      // q0 positive = cand 0; padded q1 all-zero
    float sim_mask_data[n_c_max*n_q_max] = { 0,0,-1e9f,  -1e9f,-1e9f,-1e9f };

    memcpy(li.pool_idx->data,  pool_idx_data,  sizeof(pool_idx_data));
    memcpy(li.query_idx->data, query_idx_data, sizeof(query_idx_data));
    memcpy(li.cand_idx->data,  cand_idx_data,  sizeof(cand_idx_data));
    memcpy(li.labels->data,    labels_data,    sizeof(labels_data));
    memcpy(li.sim_mask->data,  sim_mask_data,  sizeof(sim_mask_data));

    ggml_graph_compute_with_ctx(ctx, gf, 2);

    float loss_val = ((float *) loss->data)[0];

    // Reference (numpy, same formulas — see scripts/embed-parity-test.py Task 7):
    //   pooled = embd[[1,3,5]]; rmsn = x / sqrt(mean(x^2)+1e-6)
    //   sim[c][q] = dot(rmsn_cand[c], rmsn_query[q]) / (temperature * n_embd)
    //   loss = -log softmax(sim[:,0] + mask)[0]  (only q0 contributes)
    // Expected: cos(query,pos)=0.9885, cos(query,neg)=-0.9515
    //   sim_pos = 0.9885/0.05 = 19.770 ; sim_neg = -0.9515/0.05 = -19.030
    //   loss = log(1 + exp(sim_neg - sim_pos)) = log(1+exp(-38.80)) ≈ 1.4e-17 ≈ 0
    // A near-perfect triplet must give near-zero loss:
    if (!(loss_val >= 0.0f && loss_val < 1e-4f)) {
        fprintf(stderr, "FAIL: loss=%g, expected ~0 for well-separated triplet\n", loss_val);
        return 1;
    }

    // flip labels so the NEGATIVE is marked positive — loss must be large (≈ 38.8)
    float labels_flip[n_c_max*n_q_max] = { 0,1,0,  0,0,0 };
    memcpy(li.labels->data, labels_flip, sizeof(labels_flip));
    ggml_graph_compute_with_ctx(ctx, gf, 2);
    float loss_bad = ((float *) loss->data)[0];
    if (!(loss_bad > 10.0f)) {
        fprintf(stderr, "FAIL: flipped-label loss=%g, expected > 10\n", loss_bad);
        return 1;
    }

    printf("OK test-embed-infonce (loss_good=%g loss_bad=%g)\n", loss_val, loss_bad);
    ggml_free(ctx);
    return 0;
}
