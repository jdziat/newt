// Micro-benchmark of the CPU chunked cross-entropy ops (forward, d_hidden, d_weight) on synthetic tensors at vocab 248320, hidden 2048.
// usage: bench-ce-chunked-cpu <threads> <tokens> [vocab] [hidden]    peak RSS about 4.2 GB (weight 2.0 GB + d_weight 2.0 GB)
#include "ggml.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static double run(struct ggml_cgraph * gf, int nth) {
    struct ggml_cplan plan = ggml_graph_plan(gf, nth, nullptr);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = work.data();
    auto t0 = std::chrono::steady_clock::now();
    ggml_graph_compute(gf, &plan);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 16;
    const int64_t T = argc > 2 ? atoll(argv[2]) : 256;
    const int64_t V = argc > 3 ? atoll(argv[3]) : 248320;
    const int64_t hid = argc > 4 ? atoll(argv[4]) : 2048;
    struct ggml_init_params ip = { (size_t)hid * V * 8 + (size_t)hid * T * 8 + (16 << 20), nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hid, T);
    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hid, V);
    struct ggml_tensor * lb = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    struct ggml_tensor * gr = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    uint64_t s = 12345;
    auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (float)((int32_t)((s >> 20) & 0xFFF) - (1 << 11)) / (1 << 11); };
    for (int64_t i = 0; i < hid * T; ++i) ((float *) h->data)[i] = 0.3f * rnd();
    for (int64_t i = 0; i < hid * V; ++i) ((float *) w->data)[i] = 0.3f * rnd();
    for (int64_t t = 0; t < T; ++t) ((int32_t *) lb->data)[t] = (t % 4 == 3) ? -1 : (int32_t)((t * 7919) % V);
    *(float *) gr->data = 1.0f;
    struct ggml_tensor * loss = ggml_cross_entropy_loss_chunked(ctx, h, w, lb, 4096);
    struct ggml_tensor * dh = ggml_cross_entropy_loss_chunked_back(ctx, gr, h, w, lb, 4096, 0);
    struct ggml_tensor * dw = ggml_cross_entropy_loss_chunked_back(ctx, gr, h, w, lb, 4096, 1);
    double t[3]; struct ggml_tensor * ops[3] = { loss, dh, dw };
    for (int i = 0; i < 3; ++i) {
        struct ggml_cgraph * g = ggml_new_graph(ctx); ggml_build_forward_expand(g, ops[i]); t[i] = run(g, nth);
    }
    printf("threads %d tokens %lld vocab %lld hidden %lld: forward %.3f s, d_hidden %.3f s, d_weight %.3f s, total %.3f s (loss %.6f)\n",
           nth, (long long) T, (long long) V, (long long) hid, t[0], t[1], t[2], t[0] + t[1] + t[2], *(float *) loss->data);
    ggml_free(ctx);
    return 0;
}
