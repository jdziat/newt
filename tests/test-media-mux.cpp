// mp4 AUDIO MUXING.
//
// What makes this test worth having is that it DECODES the container it just
// wrote and measures the audio that comes back out. A test that only asserted
// "the file has two streams" would pass on a silent AAC stream, which is the
// exact failure mode the muxing work could plausibly ship -- so the assertions
// below are on the decoded waveform: its level, and its FREQUENCY.
//
// The written track is a 440 Hz tone. Asserting that 440 Hz dominates rejects
// silence (no energy anywhere), rejects a stream that got noise or garbage (no
// dominant bin), and rejects a stream that somehow got the wrong buffer. A
// non-silence check alone would only reject the first of those three.
//
// This target only exists when FFmpeg is present (see tests/CMakeLists.txt);
// on a build without it there is no muxer to test.

#include "llama-media.h"
#include "llama-video-diffusion.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libswresample/swresample.h>
}

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "FAIL: %s\n      at %s:%d (%s)\n",                   \
                    (msg), __FILE__, __LINE__, #cond);                           \
            g_failures++;                                                        \
        }                                                                        \
    } while (0)

static const int    VID_W   = 64;
static const int    VID_H   = 64;
static const int    VID_N   = 30;
static const int    VID_FPS = 30;
static const int    A_RATE  = 48000;
static const int    A_CH    = 2;
static const double A_FREQ  = 440.0;

// ---------------------------------------------------------------------------
// Synthetic inputs
// ---------------------------------------------------------------------------

struct test_video {
    struct llama_video * v;
    std::vector<std::vector<unsigned char>> pix;
};

static test_video make_video(void) {
    test_video tv;
    tv.v = new llama_video();
    tv.v->num_frames = VID_N;
    tv.v->width = VID_W;
    tv.v->height = VID_H;
    tv.v->fps = VID_FPS;
    tv.v->frames = new llama_image[VID_N];
    tv.pix.resize(VID_N);
    for (int f = 0; f < VID_N; f++) {
        tv.pix[f].assign((size_t) VID_W * VID_H * 3, 0);
        for (int y = 0; y < VID_H; y++) {
            for (int x = 0; x < VID_W; x++) {
                const size_t o = ((size_t) y * VID_W + x) * 3;
                tv.pix[f][o + 0] = (unsigned char) ((x * 4 + f * 8) & 0xff);
                tv.pix[f][o + 1] = (unsigned char) ((y * 4) & 0xff);
                tv.pix[f][o + 2] = (unsigned char) ((f * 8) & 0xff);
            }
        }
        tv.v->frames[f].width = VID_W;
        tv.v->frames[f].height = VID_H;
        tv.v->frames[f].channels = 3;
        tv.v->frames[f].format = LLAMA_PIXEL_FORMAT_RGB;
        tv.v->frames[f].data = tv.pix[f].data();
    }
    return tv;
}

static void free_video(test_video & tv) {
    // The pixel buffers are owned by tv.pix, so hand back a shell the library's
    // free() will not try to stbi_image_free.
    for (int f = 0; f < VID_N; f++) { tv.v->frames[f].data = nullptr; }
    delete[] tv.v->frames;
    delete tv.v;
    tv.v = nullptr;
}

// n_frames per channel of a 440 Hz tone at the given amplitude, raised-cosine
// faded at both ends.
//
// The fade is not cosmetic. A tone that starts and stops on a discontinuity is
// broadband, and AAC reconstructs a broadband edge with substantial ringing --
// measured here at +22% over the input peak, which is more than the 1 dB the
// headroom assertions are trying to see. Fading makes the codec's overshoot a
// couple of percent, so the peak that comes back out of the container is a
// measurement of OUR gain rather than of the encoder's transient behaviour.
static std::vector<float> make_tone(int n_frames, float amp) {
    std::vector<float> s((size_t) n_frames * A_CH);
    const int fade = n_frames / 8;
    for (int i = 0; i < n_frames; i++) {
        double w = 1.0;
        if (fade > 0) {
            if (i < fade)                 { w = 0.5 - 0.5 * cos(M_PI * (double) i / fade); }
            else if (i >= n_frames - fade) { w = 0.5 - 0.5 * cos(M_PI * (double) (n_frames - 1 - i) / fade); }
        }
        const float v = (float) (amp * w * sin(2.0 * M_PI * A_FREQ * (double) i / (double) A_RATE));
        s[(size_t) i * A_CH + 0] = v;
        s[(size_t) i * A_CH + 1] = v * 0.8f;
    }
    return s;
}

// ---------------------------------------------------------------------------
// Reading the container back
// ---------------------------------------------------------------------------

struct probe_result {
    bool     opened          = false;
    int      n_streams       = 0;
    bool     has_video       = false;
    bool     has_audio       = false;
    int      video_codec     = AV_CODEC_ID_NONE;
    int      audio_codec     = AV_CODEC_ID_NONE;
    int      audio_rate      = 0;
    int      audio_channels  = 0;
    double   video_duration  = 0.0;
    double   video_fps       = 0.0;
    int64_t  video_frames    = 0;
    double   audio_duration  = 0.0;   // from the decoded sample count
    int64_t  audio_samples   = 0;     // per channel
    double   rms             = 0.0;
    double   peak            = 0.0;
    double   energy_at_freq  = 0.0;   // Goertzel at A_FREQ
    double   energy_off_freq = 0.0;   // Goertzel at 3 kHz, a control bin
};

static double goertzel(const std::vector<float> & x, double freq) {
    const double w = 2.0 * M_PI * freq / (double) A_RATE;
    const double c = 2.0 * cos(w);
    double s1 = 0.0, s2 = 0.0;
    for (float v : x) {
        const double s0 = (double) v + c * s1 - s2;
        s2 = s1; s1 = s0;
    }
    return s1 * s1 + s2 * s2 - c * s1 * s2;
}

static probe_result probe(const std::string & path) {
    probe_result r;
    AVFormatContext * fc = nullptr;
    if (avformat_open_input(&fc, path.c_str(), nullptr, nullptr) < 0) { return r; }
    if (avformat_find_stream_info(fc, nullptr) < 0) { avformat_close_input(&fc); return r; }
    r.opened = true;
    r.n_streams = (int) fc->nb_streams;

    int a_idx = -1;
    for (unsigned i = 0; i < fc->nb_streams; i++) {
        AVCodecParameters * p = fc->streams[i]->codecpar;
        if (p->codec_type == AVMEDIA_TYPE_VIDEO) {
            r.has_video = true;
            r.video_codec = p->codec_id;
            r.video_frames = fc->streams[i]->nb_frames;
            r.video_fps = av_q2d(fc->streams[i]->r_frame_rate);
            if (fc->streams[i]->duration != AV_NOPTS_VALUE) {
                r.video_duration = (double) fc->streams[i]->duration *
                                   av_q2d(fc->streams[i]->time_base);
            }
        } else if (p->codec_type == AVMEDIA_TYPE_AUDIO) {
            r.has_audio = true;
            r.audio_codec = p->codec_id;
            r.audio_rate = p->sample_rate;
            r.audio_channels = p->ch_layout.nb_channels;
            a_idx = (int) i;
        }
    }
    if (a_idx < 0) { avformat_close_input(&fc); return r; }

    // Decode the whole audio stream to interleaved float, mono-mixed.
    const AVCodec * dec = avcodec_find_decoder(fc->streams[a_idx]->codecpar->codec_id);
    AVCodecContext * cc = dec ? avcodec_alloc_context3(dec) : nullptr;
    std::vector<float> mono;
    if (cc != nullptr &&
        avcodec_parameters_to_context(cc, fc->streams[a_idx]->codecpar) >= 0 &&
        avcodec_open2(cc, dec, nullptr) >= 0) {

        // Decode to the source's OWN channel layout. Downmixing to mono here
        // would put swresample's mixing matrix between the container and the
        // assertions -- and it is not unity, so a peak measured through it is
        // not the container's peak.
        SwrContext * swr = nullptr;
        AVChannelLayout out_layout;
        av_channel_layout_copy(&out_layout, &cc->ch_layout);
        swr_alloc_set_opts2(&swr, &out_layout, AV_SAMPLE_FMT_FLT, A_RATE,
                            &cc->ch_layout, cc->sample_fmt, cc->sample_rate, 0, nullptr);
        if (swr != nullptr && swr_init(swr) >= 0) {
            AVPacket * pkt = av_packet_alloc();
            AVFrame  * frm = av_frame_alloc();
            std::vector<float> tmp;
            const int nch = cc->ch_layout.nb_channels;
            auto drain = [&](void) {
                while (avcodec_receive_frame(cc, frm) >= 0) {
                    const int want = (int) (swr_get_delay(swr, cc->sample_rate) + frm->nb_samples);
                    tmp.resize((size_t) want * (size_t) nch);
                    uint8_t * out[1] = { (uint8_t *) tmp.data() };
                    const int got = swr_convert(swr, out, want,
                                                (const uint8_t **) frm->data, frm->nb_samples);
                    for (int i = 0; i < got * nch; i++) { mono.push_back(tmp[(size_t) i]); }
                    av_frame_unref(frm);
                }
            };
            while (av_read_frame(fc, pkt) >= 0) {
                if (pkt->stream_index == a_idx && avcodec_send_packet(cc, pkt) >= 0) {
                    drain();
                }
                av_packet_unref(pkt);
            }
            avcodec_send_packet(cc, nullptr);
            drain();
            av_frame_free(&frm);
            av_packet_free(&pkt);
            swr_free(&swr);
        }
        av_channel_layout_uninit(&out_layout);
    }
    if (cc != nullptr) { avcodec_free_context(&cc); }
    avformat_close_input(&fc);

    if (!mono.empty() && r.audio_channels > 0) {
        // `mono` is interleaved at r.audio_channels.
        r.audio_samples = (int64_t) (mono.size() / (size_t) r.audio_channels);
        r.audio_duration = (double) r.audio_samples / (double) A_RATE;
        double acc = 0.0;
        for (float v : mono) {
            acc += (double) v * (double) v;
            if (fabs((double) v) > r.peak) { r.peak = fabs((double) v); }
        }
        r.rms = sqrt(acc / (double) mono.size());
        std::vector<float> ch0((size_t) r.audio_samples);
        for (size_t i = 0; i < ch0.size(); i++) {
            ch0[i] = mono[i * (size_t) r.audio_channels];
        }
        r.energy_at_freq  = goertzel(ch0, A_FREQ);
        r.energy_off_freq = goertzel(ch0, 3000.0);
    }
    return r;
}

// ---------------------------------------------------------------------------

// ---- the ENCODER'S LOOK, measured by decoding what it wrote ----------------
//
// Until 2026-09-14 the writer ran libx264 in one-pass average-bitrate mode at
// 4 Mbps whatever the content, and a 768x512 diffusion render came back
// visibly blocked against its own PNG frames. The writer now targets a
// constant quality (crf/cq 17) unless a caller asks for a rate. This test
// writes a clip with generated-video-like texture (a moving gradient under
// per-pixel hash noise, the case ABR starves), reads it back through the
// library's own reader and requires the mean PSNR against the source frames
// to clear a bar the 4 Mbps ABR encode cannot.
static const int Q_W = 512, Q_H = 512, Q_N = 24, Q_FPS = 24;

static uint32_t q_hash(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x;
}

static void test_encoder_constant_quality(const std::string & dir) {
    std::vector<std::vector<unsigned char>> pix(Q_N);
    std::vector<llama_image> frames(Q_N);
    for (int f = 0; f < Q_N; f++) {
        pix[f].assign((size_t) Q_W * Q_H * 3, 0);
        for (int y = 0; y < Q_H; y++) {
            for (int x = 0; x < Q_W; x++) {
                const size_t o = ((size_t) y * Q_W + x) * 3;
                const uint32_t h = q_hash((uint32_t) (x * 73856093) ^ (uint32_t) (y * 19349663) ^ (uint32_t) (f * 83492791));
                // Luma noise (the same offset on all three channels): the
                // container is 4:2:0, so per-channel chroma noise would be
                // averaged away by the subsampling whatever the encoder did,
                // and this is a test of the ENCODER, not of chroma siting.
                const int n = (int) (h & 0x3f) - 32;
                auto clamp = [](int v) { return (unsigned char) (v < 0 ? 0 : v > 255 ? 255 : v); };
                pix[f][o + 0] = clamp(((x + f * 6) * 200 / Q_W) + 28 + n);
                pix[f][o + 1] = clamp((y * 200 / Q_H) + 28 + n);
                pix[f][o + 2] = clamp(128 + n);
            }
        }
        frames[f] = {};
        frames[f].width = Q_W; frames[f].height = Q_H; frames[f].channels = 3;
        frames[f].format = LLAMA_PIXEL_FORMAT_RGB; frames[f].data = pix[f].data();
    }
    llama_video v = {};
    v.num_frames = Q_N; v.width = Q_W; v.height = Q_H; v.fps = Q_FPS; v.frames = frames.data();

    // Encode the same clip twice: once the way the server does (bitrate 0 =
    // constant quality) and once at the parent's fixed 4 Mbps ABR. The
    // discriminator is the GAP: on the parent both calls took the same path
    // and the gap is zero. The absolute floor guards against both being bad.
    auto encode_and_measure = [&](int bitrate, double & mean, double & mn, int & n_read, long & bytes) {
        const std::string path = dir + "llama-test-encoder-quality-" + std::to_string(bitrate) + ".mp4";
        mean = 0.0; mn = 1e9; n_read = 0; bytes = 0;
        if (!llama_video_diffusion_export(&v, path.c_str(), nullptr, bitrate)) { return false; }
        struct llama_video_ctx * rd = llama_video_open(path.c_str());
        if (!rd) { return false; }
        double sum = 0.0;
        for (int f = 0; f < Q_N; f++) {
            llama_image im = llama_video_read_frame(rd);
            if (im.data == nullptr) { break; }
            const float p = llama_image_psnr(&im, &frames[f]);
            sum += p; n_read++; if (p < mn) { mn = p; }
            llama_image_free(&im);
        }
        llama_video_close(rd);
        mean = n_read ? sum / n_read : 0.0;
        FILE * fp = fopen(path.c_str(), "rb");
        if (fp) { fseek(fp, 0, SEEK_END); bytes = ftell(fp); fclose(fp); }
        remove(path.c_str());
        return true;
    };

    double q_mean = 0, q_min = 0, a_mean = 0, a_min = 0; int q_n = 0, a_n = 0; long q_bytes = 0, a_bytes = 0;
    CHECK(encode_and_measure(0,       q_mean, q_min, q_n, q_bytes), "the constant-quality export failed");
    CHECK(encode_and_measure(4000000, a_mean, a_min, a_n, a_bytes), "the 4 Mbps export failed");
    printf("  encoder: constant quality %d/%d frames, mean PSNR %.2f dB (min %.2f), %ld bytes\n",
           q_n, Q_N, q_mean, q_min, q_bytes);
    printf("  encoder: 4 Mbps ABR       %d/%d frames, mean PSNR %.2f dB (min %.2f), %ld bytes\n",
           a_n, Q_N, a_mean, a_min, a_bytes);
    CHECK(q_n == Q_N, "the constant-quality clip did not read back every frame");
    CHECK(a_n == Q_N, "the ABR clip did not read back every frame");
    // THE WORST FRAME IS WHAT A VIEWER SEES. One-pass ABR spends its first
    // GOP blind (measured on the parent: min 21.5 dB, mean 35.1 dB on this
    // clip), and a one-second render IS mostly its first GOP. Constant quality
    // holds every frame near the mean (min 35.4 dB). The mean gap alone is
    // small (1.3 dB) and would not have caught the defect the user saw.
    CHECK(q_min >= 30.0, "the constant-quality encode has a frame below 30 dB PSNR");
    CHECK(q_min - a_min >= 8.0, "constant quality's worst frame is not at least 8 dB better than the old 4 Mbps ABR's worst frame");
}

int main(void) {
    av_log_set_level(AV_LOG_ERROR);

    if (!llama_video_available()) {
        printf("SKIP: FFmpeg support is not compiled in; there is no muxer to test.\n");
        return 0;
    }

    const std::string dir = "/tmp/";
    const std::string av_path   = dir + "llama-test-mux-av.mp4";
    const std::string vid_path  = dir + "llama-test-mux-video.mp4";

    test_video tv = make_video();
    // Exactly as long as the video, so a duration mismatch is a real defect and
    // not the pipeline's known 0.032 s audio-grid offset.
    const int a_frames = (int) llround((double) VID_N / (double) VID_FPS * (double) A_RATE);
    const std::vector<float> tone = make_tone(a_frames, 0.5f);

    // ---- 1. the AV path -----------------------------------------------------
    bool muxed = false;
    const bool ok = llama_video_diffusion_export_av(
        tv.v, av_path.c_str(), nullptr, 0,
        tone.data(), a_frames, A_CH, A_RATE, &muxed);
    CHECK(ok, "export_av failed");
    CHECK(muxed, "export_av reported the audio was NOT muxed");

    probe_result p = probe(av_path);
    CHECK(p.opened, "the muxed mp4 could not be reopened");
    CHECK(p.n_streams == 2, "the muxed mp4 does not have exactly two streams");
    CHECK(p.has_video, "the muxed mp4 has no video stream");
    CHECK(p.has_audio, "the muxed mp4 has no audio stream");
    CHECK(p.audio_codec == AV_CODEC_ID_AAC, "the audio stream is not AAC");
    CHECK(p.audio_rate == A_RATE, "the audio stream is at the wrong sample rate");
    CHECK(p.audio_channels == A_CH, "the audio stream has the wrong channel count");

    // THE BITE. All three of these fail on a silent stream.
    CHECK(p.audio_samples > 0, "no audio decoded out of the container");
    CHECK(p.rms > 0.05,
          "the decoded audio is at or near silence -- a two-stream mp4 whose audio "
          "stream carries nothing would pass every structural check above");
    CHECK(p.peak > 0.1, "the decoded audio never leaves the noise floor");
    // ... and this one additionally fails on noise or on the wrong buffer.
    CHECK(p.energy_at_freq > 100.0 * p.energy_off_freq,
          "440 Hz does not dominate the decoded spectrum -- the container's audio "
          "is not the tone that was written into it");

    // THE VIDEO CLOCK. Checked against the container, not against the constant
    // that was passed in -- the writer shipped for its whole life declaring
    // r_frame_rate=24000/1 and a 0.001 s duration for a 25-frame clip, and no
    // assertion anywhere noticed, because a video-only mp4 with a broken clock
    // still decodes the right pixels in the right order. It only becomes a
    // visible defect next to an audio stream.
    CHECK(fabs(p.video_fps - (double) VID_FPS) < 0.01,
          "the container's declared frame rate is not the frame rate written");
    CHECK(p.video_frames == VID_N, "the container has the wrong frame count");
    const double vid_dur = (double) VID_N / (double) VID_FPS;
    // Half a frame, not two: the writer used to leave the last packet without
    // a duration, the container came out (N-1)/fps, and players at constant
    // frame rate dropped the last frame. A two-frame tolerance let that pass.
    CHECK(fabs(p.video_duration - vid_dur) < 0.5 / (double) VID_FPS,
          "the container's video duration is not frames/fps");

    // Duration: within one video frame. AAC's own frame granularity is 1024
    // samples (21 ms), so a tighter bound than a frame would be measuring the
    // codec's padding rather than our timestamps.
    CHECK(fabs(p.audio_duration - vid_dur) < 1.0 / (double) VID_FPS,
          "the muxed audio duration does not match the video duration");
    // ... and the two streams agree with EACH OTHER, which is the property a
    // player actually needs.
    CHECK(p.video_duration > 0.0 && fabs(p.audio_duration - p.video_duration) < 2.0 / (double) VID_FPS,
          "the audio and video streams in the container disagree about how long the clip is");

    printf("muxed mp4: %d streams, video codec %d, audio codec %d, %d Hz x %d ch\n",
           p.n_streams, p.video_codec, p.audio_codec, p.audio_rate, p.audio_channels);
    printf("  video: %lld frames @ %.3f fps, %.4f s\n",
           (long long) p.video_frames, p.video_fps, p.video_duration);
    printf("  decoded %lld samples (%.4f s vs %.4f s of video), rms %.5f, peak %.5f\n",
           (long long) p.audio_samples, p.audio_duration, vid_dur, p.rms, p.peak);
    printf("  goertzel 440 Hz %.4g vs 3 kHz %.4g  (ratio %.1f)\n",
           p.energy_at_freq, p.energy_off_freq,
           p.energy_off_freq > 0 ? p.energy_at_freq / p.energy_off_freq : INFINITY);

    // ---- 2. the video-only path is UNCHANGED --------------------------------
    //
    // Every other architecture in the tree goes through this call. If adding an
    // audio stream had leaked into it, this container would have two streams.
    bool muxed2 = true;   // deliberately seeded true: it must be written false
    const bool ok2 = llama_video_diffusion_export_av(
        tv.v, vid_path.c_str(), nullptr, 0, nullptr, 0, 0, 0, &muxed2);
    CHECK(ok2, "video-only export_av failed");
    CHECK(!muxed2, "video-only export claimed to have muxed audio");

    probe_result p2 = probe(vid_path);
    CHECK(p2.opened, "the video-only mp4 could not be reopened");
    CHECK(p2.n_streams == 1, "the video-only mp4 gained a stream");
    CHECK(p2.has_video && !p2.has_audio, "the video-only mp4 has an audio stream");

    // And the old entry point, which is what every existing caller uses.
    const bool ok3 = llama_video_diffusion_export(tv.v, vid_path.c_str(), nullptr, 0);
    CHECK(ok3, "the legacy video-only export failed");
    probe_result p3 = probe(vid_path);
    CHECK(p3.n_streams == 1 && p3.has_video && !p3.has_audio,
          "llama_video_diffusion_export is no longer video-only");

    // ---- 3. a writer without audio REFUSES audio ----------------------------
    //
    // Silently accepting and dropping it is how a caller ends up believing it
    // shipped a soundtrack.
    {
        struct llama_video_writer_ctx * w = llama_video_write_open(
            (dir + "llama-test-mux-refuse.mp4").c_str(),
            VID_W, VID_H, (double) VID_FPS, nullptr, 0);
        CHECK(w != nullptr, "could not open a video-only writer");
        if (w != nullptr) {
            CHECK(!llama_video_writer_has_audio(w),
                  "a video-only writer claims to have audio");
            CHECK(!llama_video_write_audio(w, tone.data(), a_frames),
                  "a video-only writer accepted audio instead of refusing it");
            llama_video_write_close(w);
        }
        remove((dir + "llama-test-mux-refuse.mp4").c_str());
    }

    // ---- 4. the export gain reaches the CONTAINER, not just the WAV ---------
    //
    // The muxed track and the base64 WAV must carry the same gain, or the two
    // halves of one response disagree by a dB. A clipped input peaking at 1.0
    // must come out of the container at the -1 dBFS ceiling.
    {
        const std::vector<float> hot = make_tone(a_frames, 1.0f);
        const std::string hot_path = dir + "llama-test-mux-hot.mp4";
        bool m = false;
        CHECK(llama_video_diffusion_export_av(
                  tv.v, hot_path.c_str(), nullptr, 0,
                  hot.data(), a_frames, A_CH, A_RATE, &m), "hot export failed");
        CHECK(m, "hot export did not mux");
        probe_result ph = probe(hot_path);
        // AAC is lossy and overshoots, so this is a band and not an equality.
        // The point it has to make is that the peak came DOWN from full scale:
        // an unnormalised export of this tone reconstructs above 0.99.
        CHECK(ph.peak > 0.6 && ph.peak < 0.95,
              "the -1 dBFS export ceiling did not reach the muxed container");
        // And the same thing measured RELATIVELY, which does not depend on how
        // much this particular libavcodec overshoots. The two inputs differ by
        // exactly 2x. With the gain applied to the hot one and not to the other
        // the decoded peaks must differ by ceiling/0.5 = 1.7825x; without it
        // they would differ by 2x. The bound sits between the two.
        //
        // This is the WEAKER of the two checks and its margin is named here so
        // it is not mistaken for a comfortable one: measured 1.758 with the
        // gain and 1.897 without (the unnormalised case does not reach 2.0
        // because a full-scale input saturates inside the codec), so the bound
        // has about 4% either side. The absolute ceiling check above is the one
        // that rejects decisively -- 0.927 with the gain, 0.99992 without.
        CHECK(p.peak > 0.0 && ph.peak / p.peak < 1.85,
              "the hot export is 2x the quiet one -- the export gain was not applied");
        printf("  hot (peak 1.0) input -> container peak %.5f (%.2f dBFS), "
               "%.4fx the peak-0.5 export (unnormalised would be 2.0)\n",
               ph.peak, 20.0 * log10(ph.peak > 0 ? ph.peak : 1e-12),
               p.peak > 0 ? ph.peak / p.peak : 0.0);
        remove(hot_path.c_str());
    }

    free_video(tv);
    remove(av_path.c_str());
    remove(vid_path.c_str());

    test_encoder_constant_quality(dir);

    if (g_failures != 0) {
        fprintf(stderr, "\n%d check(s) FAILED\n", g_failures);
        return 1;
    }
    printf("\nAll mp4 audio-muxing checks passed.\n");
    return 0;
}
