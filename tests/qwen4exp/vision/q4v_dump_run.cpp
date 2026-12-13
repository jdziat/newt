// q4v-dump-run: runs the clip vision tower of a Qwen4 mmproj GGUF on a raw float32 CHW image (the exact input tests/qwen4exp/vision/vision_ref.py
// dumps) and writes the stages that script writes: pos.bin (patch embed + patch bias + learned position embedding), blk_<i>.bin, merged.bin.
//   q4v-dump-run MMPROJ.gguf IMAGE_F32.bin W H OUT_DIR [threads] [--gpu] [--frame2 IMAGE2_F32.bin [--ignore-frame2]]
//        --frame2: the second frame of a video temporal patch (the same CHW float32 layout); --ignore-frame2 is the RED control: it is read and then dropped, so the
//        tower sees the one frame repeated, as for an image
//   env Q4V_FA=1 turns flash attention on (default off: the float32 softmax path), Q4V_NODES=A:B dumps graph nodes A..B-1 as node_<index>_<op>.bin
//   q4v-dump-run MMPROJ.gguf --image FILE.jpg OUT_DIR [threads] [--gpu]    the C++ preprocessing (clip_image_preprocess) on a picture; writes
//                                                       image_f32.bin (CHW, what the tower is fed), grid.txt, pixel_values.bin (HF patch order) and the stages
//   q4v-dump-run MMPROJ.gguf --video FRAMES.u8 W H N OUT_DIR [threads] [--gpu]    a clip of N RGB uint8 frames (W x H, one after the other, as a raw file): the C++ video
//                                                       preprocessing (clip_video_preprocess) and the tower on every temporal patch. Writes frame_size.txt (w h of the resized
//                                                       frames), grid.txt ("G h w" in patches), pixel_values.bin (every group in the HF pixel_values_videos layout, patch order of
//                                                       the merge blocks, [G*h*w, 3*2*p*p]) and merged.bin (the embeddings of the groups, one after the other)
// Stages are captured with the ggml scheduler eval callback from the named graph tensors; all values are float32 [tokens, features].
#include "clip.h"
#include "clip-impl.h"
#include "ggml.h"
#include "ggml-backend.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct stages {
    std::string dir;
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    const char * name = ggml_get_name(t);
    // Q4V_NODES=A:B additionally dumps every float32 graph node whose position in the evaluation order is in [A, B) as node_<index>_<op>.bin,
    // to find the first operation that departs from another backend (two runs with the same range are compared node by node)
    static int node_a = -1, node_b = -1;
    static std::map<const ggml_tensor *, int> node_idx;
    static bool node_init = false;
    if (!node_init) {
        node_init = true;
        if (const char * e = getenv("Q4V_NODES")) {
            sscanf(e, "%d:%d", &node_a, &node_b);
        }
    }
    if (ask) {
        node_idx[t] = (int) node_idx.size();
    }
    const int idx = node_idx.count(t) ? node_idx[t] : -1;
    const bool node = idx >= node_a && idx < node_b && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE;
    const bool stage = !strcmp(name, "inp_pos_emb") || !strncmp(name, "layer_out-", 10);
    // Q4V_QKV=L dumps the query, key and value that block L's attention receives (after the projections, the per-head norms and the rotary embedding),
    // as attn_{q,k,v}_<L>.bin, float32 [head, n_head, tokens]: the real activations the flash attention kernel is judged on
    static const char * qkv_layer = getenv("Q4V_QKV");
    const bool qkv = qkv_layer && (!strcmp(name, (std::string("attn_q-") + qkv_layer).c_str()) || !strcmp(name, (std::string("attn_k-") + qkv_layer).c_str()) ||
                                   !strcmp(name, (std::string("attn_v-") + qkv_layer).c_str()));
    const bool want = stage || node || qkv;
    if (ask) {
        return want;
    }
    if (!want) {
        return true;
    }
    std::vector<float> buf(ggml_nelements(t));
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
    } else {
        // a strided view (the value of a fused QKV projection): gather it row by row
        GGML_ASSERT(t->nb[0] == sizeof(float));
        size_t k = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < t->ne[1]; ++i1, k += t->ne[0]) {
                    ggml_backend_tensor_get(t, buf.data() + k, i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1], t->ne[0] * sizeof(float));
                }
            }
        }
    }
    std::string f = ((stages *) ud)->dir + "/" + (qkv ? std::string(name, 6) + "_" + (name + 7) : stage ? (!strcmp(name, "inp_pos_emb") ? std::string("pos") : "blk_" + std::string(name + 10)) : "node_" + std::to_string(idx) + "_" + ggml_op_name(t->op)) + ".bin";
    FILE * fp = fopen(f.c_str(), "wb");
    GGML_ASSERT(fp && "cannot open the dump file");
    fwrite(buf.data(), sizeof(float), buf.size(), fp);
    fclose(fp);
    return true;
}

static void write_f32(const std::string & f, const float * p, size_t n) {
    FILE * fp = fopen(f.c_str(), "wb");
    GGML_ASSERT(fp && "cannot open the dump file");
    fwrite(p, sizeof(float), n, fp);
    fclose(fp);
}

// the HF pixel_values layout of one temporal patch: [(H/p)*(W/p), 3*2*p*p], patches in merge-block order, (channel, t, py, px) inside a patch
static void hf_pixel_values(const clip_image_f32 & g, int p, std::vector<float> & px) {
    const int m = 2, w = g.nx, h = g.ny, gh = h / p, gw = w / p;
    for (int by = 0; by < gh/m; ++by) for (int bx = 0; bx < gw/m; ++bx) for (int iy = 0; iy < m; ++iy) for (int ix = 0; ix < m; ++ix)
        for (int k = 0; k < 3; ++k) for (int t = 0; t < 2; ++t) for (int yy = 0; yy < p; ++yy) for (int xx = 0; xx < p; ++xx)
            px.push_back((t == 0 ? g.buf : g.buf2)[3*((size_t) ((by*m + iy)*p + yy)*w + (bx*m + ix)*p + xx) + k]);
}

static int run_video(int argc, char ** argv) {
    if (argc < 8) {
        fprintf(stderr, "usage: %s MMPROJ --video FRAMES.u8 W H N OUT_DIR [threads] [--gpu]\n", argv[0]);
        return 2;
    }
    const int w = atoi(argv[4]), h = atoi(argv[5]), n = atoi(argv[6]);
    const std::string out_dir = argv[7];
    const int nt = argc > 8 && argv[8][0] != '-' ? atoi(argv[8]) : 8;
    bool gpu = false;
    for (int i = 8; i < argc; ++i) { gpu = gpu || !strcmp(argv[i], "--gpu"); }
    stages st{out_dir};
    clip_context_params cp{};
    cp.use_gpu = gpu;
    cp.flash_attn_type = getenv("Q4V_FA") ? CLIP_FLASH_ATTN_TYPE_ENABLED : CLIP_FLASH_ATTN_TYPE_DISABLED;
    cp.warmup = false;
    clip_init_result r = clip_init(argv[1], cp);
    if (!r.ctx_v || !clip_has_video(r.ctx_v)) {
        fprintf(stderr, "clip_init failed or the tower has no video support\n");
        return 1;
    }
    std::vector<clip_image_u8_ptr> frames;
    std::vector<const clip_image_u8 *> ptrs;
    FILE * fp = fopen(argv[3], "rb");
    for (int i = 0; fp && i < n; ++i) {
        clip_image_u8_ptr f(clip_image_u8_init());
        f->nx = w;
        f->ny = h;
        f->buf.resize((size_t) 3*w*h);
        if (fread(f->buf.data(), 1, f->buf.size(), fp) != f->buf.size()) { fclose(fp); fp = nullptr; break; }
        ptrs.push_back(f.get());
        frames.push_back(std::move(f));
    }
    if (!fp) {
        fprintf(stderr, "cannot read %d frames of %dx%d from %s\n", n, w, h, argv[3]);
        return 1;
    }
    fclose(fp);
    clip_image_f32_batch groups;
    if (!clip_video_preprocess(r.ctx_v, ptrs.data(), ptrs.size(), &groups)) {
        fprintf(stderr, "clip_video_preprocess failed\n");
        return 1;
    }
    const int p = clip_get_patch_size(r.ctx_v), n_embd = clip_n_mmproj_embd(r.ctx_v);
    const clip_image_f32 & g0 = *groups.entries[0];
    std::vector<float> px, all;
    for (const auto & g : groups.entries) {
        hf_pixel_values(*g, p, px);
        std::vector<float> out((size_t) clip_n_output_tokens(r.ctx_v, g.get()) * n_embd);
        if (!clip_image_encode(r.ctx_v, nt, g.get(), out.data())) {
            fprintf(stderr, "encode failed\n");
            return 1;
        }
        all.insert(all.end(), out.begin(), out.end());
    }
    write_f32(out_dir + "/pixel_values.bin", px.data(), px.size());
    write_f32(out_dir + "/merged.bin", all.data(), all.size());
    FILE * gt = fopen((out_dir + "/grid.txt").c_str(), "w");
    GGML_ASSERT(gt && "cannot open grid.txt");
    fprintf(gt, "%zu %d %d\n", groups.entries.size(), g0.ny / p, g0.nx / p);
    fclose(gt);
    printf("clip %d frames %dx%d -> %zu groups of %dx%d, %zu embeddings of %d\n", n, w, h, groups.entries.size(), g0.nx, g0.ny, all.size() / n_embd, n_embd);
    clip_free(r.ctx_v);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 3 && !strcmp(argv[2], "--video")) {
        return run_video(argc, argv);
    }
    const bool from_image = argc > 3 && !strcmp(argv[2], "--image");
    if (argc < (from_image ? 5 : 6)) {
        fprintf(stderr, "usage: %s MMPROJ IMAGE_F32 W H OUT_DIR [threads] [--gpu]\n       %s MMPROJ --image FILE OUT_DIR [threads] [--gpu]\n", argv[0], argv[0]);
        return 2;
    }
    const int first_opt = from_image ? 5 : 6;
    const int nt = argc > first_opt && argv[first_opt][0] != '-' ? atoi(argv[first_opt]) : 8;
    bool gpu = false, ignore_frame2 = false;
    const char * frame2 = nullptr;
    for (int i = first_opt; i < argc; ++i) {
        gpu = gpu || !strcmp(argv[i], "--gpu");
        ignore_frame2 = ignore_frame2 || !strcmp(argv[i], "--ignore-frame2");
        if (!strcmp(argv[i], "--frame2") && i + 1 < argc) { frame2 = argv[i + 1]; }
    }
    stages st{argv[from_image ? 4 : 5]};

    clip_context_params cp{};
    cp.use_gpu = gpu;
    cp.flash_attn_type = getenv("Q4V_FA") ? CLIP_FLASH_ATTN_TYPE_ENABLED : CLIP_FLASH_ATTN_TYPE_DISABLED;   // Q4V_FA=1: the flash attention path (F16 K and V) a server picks on a GPU
    cp.image_min_tokens = 0;
    cp.image_max_tokens = 0;
    cp.warmup = false;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &st;
    clip_init_result r = clip_init(argv[1], cp);
    if (!r.ctx_v) {
        fprintf(stderr, "clip_init failed\n");
        return 1;
    }

    clip_image_f32 * img = clip_image_f32_init();   // interleaved HWC (clip_image_batch_encode de-interleaves into the CHW inp_raw)
    int w = 0, h = 0;
    if (from_image) {
        int c = 0;
        unsigned char * data = stbi_load(argv[3], &w, &h, &c, 3);
        if (!data) {
            fprintf(stderr, "cannot decode %s\n", argv[3]);
            return 1;
        }
        clip_image_u8 * u8 = clip_image_u8_init();
        u8->nx = w;
        u8->ny = h;
        u8->buf.assign(data, data + (size_t) 3*w*h);
        stbi_image_free(data);
        clip_image_f32_batch * batch = clip_image_f32_batch_init();
        if (!clip_image_preprocess(r.ctx_v, u8, batch) || clip_image_f32_batch_n_images(batch) != 1) {
            fprintf(stderr, "preprocess failed or produced %zu images\n", clip_image_f32_batch_n_images(batch));
            return 1;
        }
        *img = *clip_image_f32_get_img(batch, 0);
        w = img->nx;
        h = img->ny;
        std::vector<float> chw((size_t) 3*w*h);
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int k = 0; k < 3; ++k) chw[(size_t) k*w*h + (size_t) y*w + x] = img->buf[3*((size_t) y*w + x) + k];
        write_f32(st.dir + "/image_f32.bin", chw.data(), chw.size());
        FILE * g = fopen((st.dir + "/grid.txt").c_str(), "w");
        GGML_ASSERT(g && "cannot open grid.txt");
        fprintf(g, "1 %d %d\n", h / clip_get_patch_size(r.ctx_v), w / clip_get_patch_size(r.ctx_v));
        fclose(g);
        // pixel_values of the HF processor: [(H/p)*(W/p), 3*2*p*p], patches in merge-block order, one frame repeated over the temporal patch
        const int p = clip_get_patch_size(r.ctx_v), m = 2, gh = h / p, gw = w / p;
        std::vector<float> px; px.reserve((size_t) gh*gw*3*2*p*p);
        for (int by = 0; by < gh/m; ++by) for (int bx = 0; bx < gw/m; ++bx) for (int iy = 0; iy < m; ++iy) for (int ix = 0; ix < m; ++ix)
            for (int k = 0; k < 3; ++k) for (int t = 0; t < 2; ++t) for (int yy = 0; yy < p; ++yy) for (int xx = 0; xx < p; ++xx)
                px.push_back(chw[(size_t) k*w*h + (size_t) ((by*m + iy)*p + yy)*w + (bx*m + ix)*p + xx]);
        write_f32(st.dir + "/pixel_values.bin", px.data(), px.size());
    } else {
        w = atoi(argv[3]);
        h = atoi(argv[4]);
        std::vector<float> chw((size_t) 3*w*h);
        FILE * fp = fopen(argv[2], "rb");
        const bool ok = fp && fread(chw.data(), sizeof(float), chw.size(), fp) == chw.size();
        if (fp) fclose(fp);
        if (!ok) {
            fprintf(stderr, "cannot read image\n");
            return 1;
        }
        img->nx = w;
        img->ny = h;
        img->buf.resize((size_t) 3*w*h);
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int c = 0; c < 3; ++c) img->buf[3*((size_t) y*w + x) + c] = chw[(size_t) c*w*h + (size_t) y*w + x];
        if (frame2) {
            std::vector<float> chw2((size_t) 3*w*h);
            FILE * f2 = fopen(frame2, "rb");
            const bool ok2 = f2 && fread(chw2.data(), sizeof(float), chw2.size(), f2) == chw2.size();
            if (f2) fclose(f2);
            if (!ok2) {
                fprintf(stderr, "cannot read frame2\n");
                return 1;
            }
            if (!ignore_frame2) {
                img->buf2.resize((size_t) 3*w*h);
                for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int c = 0; c < 3; ++c) img->buf2[3*((size_t) y*w + x) + c] = chw2[(size_t) c*w*h + (size_t) y*w + x];
            }
        }
    }
    const int n_tok = clip_n_output_tokens(r.ctx_v, img);
    const int n_embd = clip_n_mmproj_embd(r.ctx_v);
    std::vector<float> out((size_t) n_tok * n_embd);
    if (!clip_image_encode(r.ctx_v, nt, img, out.data())) {
        fprintf(stderr, "encode failed\n");
        return 1;
    }
    write_f32(st.dir + "/merged.bin", out.data(), out.size());
    printf("image %dx%d tokens %d embd %d\n", w, h, n_tok, n_embd);
    clip_free(r.ctx_v);
    return 0;
}
