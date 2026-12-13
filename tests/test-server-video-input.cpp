// Server request path for video input (tools/server/server-common.cpp), no model and no socket: the `video_url` / `video` content part of /v1/chat/completions
// (a list of frames plus the frame rate: no container decoder is linked), the envelope that carries it to process_mtmd_prompt, and the refusals.
//   build/bin/test-server-video-input     (from the repo root)
#include "server-common.h"

#include "chat.h"
#include "common.h"
#include "log.h"
#include "mtmd.h"

#include <iostream>
#include <stdexcept>
#include <string>

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond << std::endl;        \
            throw std::runtime_error("test failed");                                                 \
        }                                                                                            \
    } while (0)

static const char * TEMPLATE = "{%- for m in messages -%}{{- m['role'] + ': ' + m['content'] + '\\n' -}}{%- endfor -%}{%- if add_generation_prompt -%}assistant: {%- endif -%}";

static server_chat_params make_params(bool allow_video) {
    server_chat_params p {
        /* use_jinja             */ true,
        /* prefill_assistant     */ true,
        /* reasoning_format      */ COMMON_REASONING_FORMAT_NONE,
        /* chat_template_kwargs  */ {},
        /* tmpls                 */ common_chat_templates_ptr(common_chat_templates_init(nullptr, TEMPLATE, "<s>", "</s>")),
        /* allow_image           */ true,
        /* allow_audio           */ false,
        /* enable_thinking       */ false,
        /* media_path            */ "",
    };
    p.allow_video = allow_video;
    return p;
}

// a 1 x 1 PNG (red), base64, as a data URI: one frame
static const char * PNG_URI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==";

static json body_with(const json & part) {
    return json{{"model", "m"}, {"messages", json::array({json{{"role", "user"}, {"content", json::array({json{{"type", "text"}, {"text", "what happens?"}}, part})}}})}};
}

static std::string error_of(const json & part, const server_chat_params & opt) {
    json b = body_with(part);
    std::vector<raw_buffer> files;
    try {
        oaicompat_chat_params_parse(b, opt, files);
    } catch (const std::exception & e) {
        return e.what();
    }
    return "";
}

int main() {
    common_log_set_verbosity_thold(-1);
    const json frames = json::array({json{{"url", PNG_URI}}, PNG_URI, json{{"url", PNG_URI}}});

    // 1. a clip: the frames and the frame rate become ONE media buffer and ONE marker in the prompt
    for (const char * type : { "video_url", "video" }) {
        json b = body_with(json{{"type", type}, {type, json{{"frames", frames}, {"fps", 2.0}}}});
        std::vector<raw_buffer> files;
        json out = oaicompat_chat_params_parse(b, make_params(true), files);
        CHECK(files.size() == 1);
        const std::string prompt = out.at("prompt").get<std::string>();
        const std::string marker = mtmd_default_marker();
        CHECK(prompt.find(marker) != std::string::npos);
        CHECK(prompt.find(marker, prompt.find(marker) + 1) == std::string::npos);   // one marker for the whole clip
        server_video v;
        CHECK(server_video_unpack(files[0], v));
        CHECK(v.frames.size() == 3 && v.fps == 2.0f && v.frame_indices.empty());
        CHECK(v.frames[0].size() > 60 && v.frames[1] == v.frames[0]);
    }

    // 2. the original frame rate and the indices of the sampled frames (the HF metadata form)
    {
        json b = body_with(json{{"type", "video_url"}, {"video_url", json{{"frames", frames}, {"fps", 24}, {"frame_indices", json::array({0, 12, 24})}}}});
        std::vector<raw_buffer> files;
        oaicompat_chat_params_parse(b, make_params(true), files);
        server_video v;
        CHECK(server_video_unpack(files[0], v));
        CHECK(v.fps == 24.0f && v.frame_indices == (std::vector<int64_t>{0, 12, 24}));
    }

    // 3. refusals, each with its own message: no support, no frames (an mp4 url: no container decoder), no fps, one frame, bad indices, bad frame
    const auto ok = make_params(true);
    CHECK(error_of(json{{"type", "video_url"}, {"video_url", json{{"frames", frames}, {"fps", 2}}}}, make_params(false)).find("video input is not supported") != std::string::npos);
    CHECK(error_of(json{{"type", "video_url"}, {"video_url", json{{"url", "https://example.com/a.mp4"}}}}, ok).find("frames") != std::string::npos);
    CHECK(error_of(json{{"type", "video_url"}, {"video_url", json{{"frames", frames}}}}, ok).find("fps") != std::string::npos);
    CHECK(error_of(json{{"type", "video_url"}, {"video_url", json{{"frames", frames}, {"fps", 0}}}}, ok).find("fps") != std::string::npos);
    CHECK(error_of(json{{"type", "video_url"}, {"video_url", json{{"frames", json::array({PNG_URI})}, {"fps", 2}}}}, ok).find("at least 2 frames") != std::string::npos);
    CHECK(error_of(json{{"type", "video_url"}, {"video_url", json{{"frames", frames}, {"fps", 2}, {"frame_indices", json::array({0, 1})}}}}, ok).find("frame_indices") != std::string::npos);
    CHECK(error_of(json{{"type", "video_url"}, {"video_url", json{{"frames", json::array({PNG_URI, "data:text/plain;base64,AAAA"})}, {"fps", 2}}}}, ok) != "");
    {
        json many = json::array();
        for (int i = 0; i < MTMD_VIDEO_MAX_FRAMES + 1; ++i) many.push_back(PNG_URI);
        CHECK(error_of(json{{"type", "video_url"}, {"video_url", json{{"frames", many}, {"fps", 2}}}}, ok).find("at most") != std::string::npos);
    }

    // 4. the envelope is bounds-checked: a truncated or inconsistent buffer is refused, never read past its end
    {
        std::vector<raw_buffer> fr = { raw_buffer(10, 1), raw_buffer(20, 2) };
        raw_buffer env = server_video_pack(fr, 3.5f, {});
        server_video v;
        CHECK(server_video_unpack(env, v) && v.frames.size() == 2 && v.frames[1].size() == 20 && v.fps == 3.5f);
        for (size_t cut = 0; cut < env.size(); ++cut) {
            raw_buffer t(env.begin(), env.begin() + cut);
            server_video w;
            CHECK(!server_video_unpack(t, w) || cut == env.size());
        }
        raw_buffer lie = env;                                    // a frame length that runs past the end
        lie[8 + 4 + 4 + 4] = 0xff; lie[8 + 4 + 4 + 5] = 0xff; lie[8 + 4 + 4 + 6] = 0xff; lie[8 + 4 + 4 + 7] = 0x7f;
        server_video w;
        CHECK(!server_video_unpack(lie, w));
        raw_buffer png = { 0x89, 'P', 'N', 'G' };                // an ordinary image is not an envelope
        CHECK(!server_video_unpack(png, w));
    }
    std::cout << "OK" << std::endl;
    return 0;
}
