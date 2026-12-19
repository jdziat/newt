// q4v-dump-run: runs the clip vision tower of a Qwen4 mmproj GGUF on a raw float32 CHW image (the exact input tests/qwen4exp/vision/vision_ref.py
// dumps) and writes the stages that script writes: pos.bin (patch embed + patch bias + learned position embedding), blk_<i>.bin, merged.bin.
//   q4v-dump-run MMPROJ.gguf IMAGE_F32.bin W H OUT_DIR [threads] [--gpu] [--frame2 IMAGE2_F32.bin [--ignore-frame2]]
//        --frame2: the second frame of a video temporal patch (the same CHW float32 layout); --ignore-frame2 is the RED control: it is read and then dropped, so the
//        tower sees the one frame repeated, as for an image
//   env Q4V_FA=1 turns flash attention on (default off: the float32 softmax path), Q4V_NODES=A:B dumps graph nodes A..B-1 as node_<index>_<op>.bin
//   q4v-dump-run MMPROJ.gguf --image FILE.jpg OUT_DIR [threads] [--gpu]    the C++ preprocessing on a picture; writes
//                                                       image_f32.bin (CHW, what the tower is fed), grid.txt, pixel_values.bin (HF patch order) and the stages
//   q4v-dump-run MMPROJ.gguf --video FRAMES.u8 W H N OUT_DIR [threads] [--gpu]    a clip of N RGB uint8 frames (W x H, one after the other, as a raw file): the C++ video
//                                                       preprocessing and the tower on every temporal patch. Writes frame_size.txt (w h of the resized
//                                                       frames), grid.txt ("G h w" in patches), pixel_values.bin (every group in the HF pixel_values_videos layout, patch order of
//                                                       the merge blocks, [G*h*w, 3*2*p*p]) and merged.bin (the embeddings of the groups, one after the other)
// Stages are captured with the ggml scheduler eval callback from the named graph tensors; all values are float32 [tokens, features].
#include "mtmd-image.h"
#include "mtmd-model.h"
#include "mtmd-subcontext.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "wuffs/wuffs-image.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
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
static void hf_pixel_values(const mtmd_image_f32 & g0, const mtmd_image_f32 & g1, int p, std::vector<float> & px) {
    const int m = 2, w = g0.nx(), h = g0.ny(), gh = h / p, gw = w / p;
    const auto & b0 = g0.get_ro_buf();
    const auto & b1 = g1.get_ro_buf();
    for (int by = 0; by < gh/m; ++by) for (int bx = 0; bx < gw/m; ++bx) for (int iy = 0; iy < m; ++iy) for (int ix = 0; ix < m; ++ix)
        for (int k = 0; k < 3; ++k) for (int t = 0; t < 2; ++t) for (int yy = 0; yy < p; ++yy) for (int xx = 0; xx < p; ++xx)
            px.push_back((t == 0 ? b0 : b1)[3*((size_t) ((by*m + iy)*p + yy)*w + (bx*m + ix)*p + xx) + k]);
}

static bool load_vision(const char * path, bool gpu, int nt, stages * st,
                        std::unique_ptr<mtmd_backends> & backends,
                        mtmd_models & models,
                        std::unique_ptr<mtmd_subcontext> & subctx) {
    ggml_backend_dev_t dev = mtmd_select_device(gpu, nullptr);
    backends = std::make_unique<mtmd_backends>(dev, nt, 8192, st ? cb_eval : nullptr, st);
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends->backend);
    mtmd_model_params mp{};
    mp.image_min_tokens = -1;
    mp.image_max_tokens = -1;
    try {
        models = mtmd_model_load(path, mp, buft);
    } catch (const std::exception & e) {
        fprintf(stderr, "mtmd_model_load failed: %s\n", e.what());
        return false;
    }
    if (!models.v) {
        fprintf(stderr, "mmproj has no vision tower\n");
        return false;
    }
    mtmd_subctx_params sp{};
    sp.flash_attn_type = getenv("Q4V_FA") ? MTMD_FLASH_ATTN_TYPE_ENABLED : MTMD_FLASH_ATTN_TYPE_DISABLED;
    sp.warmup = false;
    subctx = std::make_unique<mtmd_subcontext>(*models.v, *backends, sp);
    return true;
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
    std::unique_ptr<mtmd_backends> backends;
    mtmd_models models;
    std::unique_ptr<mtmd_subcontext> subctx;
    if (!load_vision(argv[1], gpu, nt, nullptr, backends, models, subctx)) {
        return 1;
    }
    std::vector<mtmd_image_u8> frames;
    FILE * fp = fopen(argv[3], "rb");
    for (int i = 0; fp && i < n; ++i) {
        std::vector<uint8_t> raw((size_t) 3*w*h);
        if (fread(raw.data(), 1, raw.size(), fp) != raw.size()) { fclose(fp); fp = nullptr; break; }
        mtmd_image_u8 f;
        f.set_size({w, h}, false);
        f.cpy_buf(raw);
        frames.push_back(std::move(f));
    }
    if (!fp) {
        fprintf(stderr, "cannot read %d frames of %dx%d from %s\n", n, w, h, argv[3]);
        return 1;
    }
    fclose(fp);
    mtmd_image_preprocessor_qwen3vl preproc(models.v.get());
    mtmd_image_size tgt{w, h};
    preproc.get_video_frame_size(n, w, h, tgt);
    std::vector<mtmd_image_f32> resized;
    resized.reserve(frames.size());
    for (const auto & f : frames) {
        mtmd_image_preproc_out po = preproc.resize_to(f, tgt);
        if (po.entries.empty()) {
            fprintf(stderr, "video frame preprocess failed\n");
            return 1;
        }
        resized.push_back(std::move(po.entries[0]));
    }
    const int p = models.v->hparams.patch_size;
    const int n_embd = models.v->n_mmproj_embd();
    const size_t n_groups = (resized.size() + 1) / 2;
    std::vector<float> px, all;
    for (size_t gi = 0; gi < n_groups; ++gi) {
        const mtmd_image_f32 & f0 = resized[gi * 2];
        const mtmd_image_f32 & f1 = resized[std::min(gi * 2 + 1, resized.size() - 1)];
        hf_pixel_values(f0, f1, p, px);
        mtmd_image_f32_batch batch;
        batch.is_video = true;
        batch.entries.push_back(f0);
        batch.entries.push_back(f1);
        std::vector<float> out((size_t) models.v->n_output_tokens(&f0, true) * n_embd);
        if (!subctx->encode_batch(nt, &batch, out)) {
            fprintf(stderr, "encode failed\n");
            return 1;
        }
        all.insert(all.end(), out.begin(), out.end());
    }
    write_f32(out_dir + "/pixel_values.bin", px.data(), px.size());
    write_f32(out_dir + "/merged.bin", all.data(), all.size());
    FILE * gt = fopen((out_dir + "/grid.txt").c_str(), "w");
    GGML_ASSERT(gt && "cannot open grid.txt");
    fprintf(gt, "%zu %d %d\n", n_groups, resized[0].ny() / p, resized[0].nx() / p);
    fclose(gt);
    printf("clip %d frames %dx%d -> %zu groups of %dx%d, %zu embeddings of %d\n", n, w, h, n_groups, resized[0].nx(), resized[0].ny(), all.size() / n_embd, n_embd);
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

    std::unique_ptr<mtmd_backends> backends;
    mtmd_models models;
    std::unique_ptr<mtmd_subcontext> subctx;
    if (!load_vision(argv[1], gpu, nt, &st, backends, models, subctx)) {
        return 1;
    }

    mtmd_image_f32_batch batch;
    int w = 0, h = 0;
    if (from_image) {
        FILE * fp = fopen(argv[3], "rb");
        if (!fp) {
            fprintf(stderr, "cannot open %s\n", argv[3]);
            return 1;
        }
        fseek(fp, 0, SEEK_END);
        const long sz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        std::vector<unsigned char> file_buf(sz > 0 ? (size_t) sz : 0);
        if (sz <= 0 || fread(file_buf.data(), 1, file_buf.size(), fp) != file_buf.size()) {
            fclose(fp);
            fprintf(stderr, "cannot read %s\n", argv[3]);
            return 1;
        }
        fclose(fp);
        unsigned char * data = wuffs_image_load_rgb_from_memory(file_buf.data(), file_buf.size(), &w, &h);
        if (!data) {
            fprintf(stderr, "cannot decode %s\n", argv[3]);
            return 1;
        }
        mtmd_image_u8 u8;
        u8.set_size({w, h}, false);
        u8.cpy_buf(std::vector<uint8_t>(data, data + (size_t) 3*w*h));
        wuffs_image_free(data);

        mtmd_image_preprocessor_qwen3vl preproc(models.v.get());
        mtmd_image_preproc_out po = preproc.preprocess(u8);
        if (po.entries.size() != 1) {
            fprintf(stderr, "preprocess produced %zu images\n", po.entries.size());
            return 1;
        }
        const mtmd_image_f32 & img = po.entries[0];
        w = img.nx();
        h = img.ny();
        const auto & ibuf = img.get_ro_buf();
        std::vector<float> chw((size_t) 3*w*h);
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int k = 0; k < 3; ++k) chw[(size_t) k*w*h + (size_t) y*w + x] = ibuf[3*((size_t) y*w + x) + k];
        write_f32(st.dir + "/image_f32.bin", chw.data(), chw.size());
        FILE * g = fopen((st.dir + "/grid.txt").c_str(), "w");
        GGML_ASSERT(g && "cannot open grid.txt");
        const int p = models.v->hparams.patch_size;
        fprintf(g, "1 %d %d\n", h / p, w / p);
        fclose(g);
        // pixel_values of the HF processor: [(H/p)*(W/p), 3*2*p*p], patches in merge-block order, one frame repeated over the temporal patch
        const int m = 2, gh = h / p, gw = w / p;
        std::vector<float> px; px.reserve((size_t) gh*gw*3*2*p*p);
        for (int by = 0; by < gh/m; ++by) for (int bx = 0; bx < gw/m; ++bx) for (int iy = 0; iy < m; ++iy) for (int ix = 0; ix < m; ++ix)
            for (int k = 0; k < 3; ++k) for (int t = 0; t < 2; ++t) for (int yy = 0; yy < p; ++yy) for (int xx = 0; xx < p; ++xx)
                px.push_back(chw[(size_t) k*w*h + (size_t) ((by*m + iy)*p + yy)*w + (bx*m + ix)*p + xx]);
        write_f32(st.dir + "/pixel_values.bin", px.data(), px.size());
        batch.entries.push_back(img);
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
        std::vector<float> hwc((size_t) 3*w*h);
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int c = 0; c < 3; ++c) hwc[3*((size_t) y*w + x) + c] = chw[(size_t) c*w*h + (size_t) y*w + x];
        mtmd_image_f32 img;
        img.set_size({w, h}, false, false);
        img.cpy_buf(hwc);
        batch.entries.push_back(std::move(img));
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
                std::vector<float> hwc2((size_t) 3*w*h);
                for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int c = 0; c < 3; ++c) hwc2[3*((size_t) y*w + x) + c] = chw2[(size_t) c*w*h + (size_t) y*w + x];
                mtmd_image_f32 img2;
                img2.set_size({w, h}, false, false);
                img2.cpy_buf(hwc2);
                batch.is_video = true;
                batch.entries.push_back(std::move(img2));
            }
        }
    }
    const int n_tok = models.v->n_output_tokens(&batch.entries[0], batch.is_video);
    const int n_embd = models.v->n_mmproj_embd();
    std::vector<float> out((size_t) n_tok * n_embd);
    if (!subctx->encode_batch(nt, &batch, out)) {
        fprintf(stderr, "encode failed\n");
        return 1;
    }
    write_f32(st.dir + "/merged.bin", out.data(), out.size());
    printf("image %dx%d tokens %d embd %d\n", w, h, n_tok, n_embd);
    return 0;
}
