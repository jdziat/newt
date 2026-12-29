#include "server-video.h"
#include "server-diffusion-train.h"   // diffusion_train_active_job()
#include "server-model-select.h"
#include "server-db.h"
#include "server-common.h"
#include "common.h"
#include "log.h"
#include "base64.hpp"
#include "prompt-enhancer.h"

#include "llama-media.h"
#include "llama-gpu-reset.h"
#include "llama-dit.h"
#include "llama-ltx2.h"
#include <cpp-httplib/httplib.h>

#include <filesystem>
#include "ltx2-timeline.h"
#include "ltx2-asset-store.h"
#include "ltx2-dataset-store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <cstring>
#include <cstdlib>
#include <stdexcept>

// THE GENERATION SLOT CANNOT BE STRANDED BY AN EARLY RETURN.
//
// Found by an external contract test (2026-09-03): a named-400 validation
// return placed AFTER try_start_generating() left is_generating=true forever
// -- the single video slot then answered 503 to every request, and
// /v1/videos/cancel "acknowledged" a cancellation there was no loop to
// observe. The class fix, not the instance fix: the flag is cleared by this
// guard's destructor on EVERY exit path, so a future early return cannot
// reintroduce the strand. The pre-existing manual clears are left in place;
// a second store(false) is harmless and removing them would widen this diff.
struct video_slot_guard {
    std::atomic<bool> & flag;
    ~video_slot_guard() { flag.store(false); }
};

// ASPECT-PRESERVING CONDITIONING FIT.
//
// The LTX-2.5 image-to-video path bilinear-stretches whatever frame it is
// handed to the render size with no aspect correction. A square checkpoint
// keyed into a 768x512 render therefore came out horizontally squashed --
// the "weird effects and wobbling" of a pipeline whose stills and video
// never agreed on geometry. Rather than stretching, fit the frame the way
// an editor would: centre-crop to the target aspect ratio, then resample
// to the exact render size.
static struct llama_image fit_conditioning_image(const struct llama_image & src,
                                                      int width, int height) {
    struct llama_image out {};
    if (!src.data || src.channels != 3 || width <= 0 || height <= 0) return out;
    const double target_ar = (double) width / (double) height;
    const double src_ar = (double) src.width / (double) src.height;
    int crop_w = src.width, crop_h = src.height;
    if (src_ar > target_ar) crop_w = std::max(1, (int) std::llround(src.height * target_ar));
    else                    crop_h = std::max(1, (int) std::llround(src.width / target_ar));
    const int x0 = (src.width - crop_w) / 2;
    const int y0 = (src.height - crop_h) / 2;
    out.width = width; out.height = height; out.channels = 3;
    out.format = LLAMA_PIXEL_FORMAT_RGB;
    out.data = (unsigned char *) malloc((size_t) width * height * 3);
    if (!out.data) { out.width = out.height = out.channels = 0; return out; }
    for (int y = 0; y < height; ++y) {
        const float sy = ((y + 0.5f) * crop_h / height) - 0.5f;
        const int yy0 = std::max(0, std::min(crop_h - 1, (int) std::floor(sy)));
        const int yy1 = std::min(crop_h - 1, yy0 + 1);
        const float fy = std::max(0.0f, sy - std::floor(sy));
        for (int x = 0; x < width; ++x) {
            const float sx = ((x + 0.5f) * crop_w / width) - 0.5f;
            const int xx0 = std::max(0, std::min(crop_w - 1, (int) std::floor(sx)));
            const int xx1 = std::min(crop_w - 1, xx0 + 1);
            const float fx = std::max(0.0f, sx - std::floor(sx));
            unsigned char * d = out.data + ((size_t) y * width + x) * 3;
            for (int c = 0; c < 3; ++c) {
                const float a = src.data[((size_t)(y0 + yy0) * src.width + x0 + xx0) * 3 + c] * (1.0f - fx) +
                                src.data[((size_t)(y0 + yy0) * src.width + x0 + xx1) * 3 + c] * fx;
                const float b = src.data[((size_t)(y0 + yy1) * src.width + x0 + xx0) * 3 + c] * (1.0f - fx) +
                                src.data[((size_t)(y0 + yy1) * src.width + x0 + xx1) * 3 + c] * fx;
                d[c] = (unsigned char) std::clamp((int) std::lround(a * (1.0f - fy) + b * fy), 0, 255);
            }
        }
    }
    return out;
}

// ── THE OTHER HALF OF THE TRAINING INTERLOCK ────────────────────────────────
//
// Training and video each want the whole GPU, and until now only one direction
// was enforced: the video routes refused while a training job held the latch,
// but a training job started mid-render happily allocated on top of it.
//
// This is the mirror of diffusion_train_active_job(): a PROCESS-WIDE latch
// rather than a member of server_video_ctx, because the reader is the training
// routes, which have no handle on the video routes and should not grow one just
// to ask this question. `is_generating` cannot serve: it lives on an instance
// the training TU cannot see, and it says nothing about an in-flight model
// LOAD, which allocates exactly the VRAM the training memory gate measured as
// free.
//
// The string is the ANSWER, not a flag: whatever refuses names it verbatim.
// A SET, NOT A SLOT. The obvious shape -- one string, set on start and cleared
// on finish -- is wrong here, and quietly: a model load and a render can be in
// flight at once (a render blocks on `mtx` behind a load rather than refusing
// it), so the load finishing would clear a flag the RENDER had set and the
// device would read as free while a render was running. That is the exact
// false-negative this interlock exists to prevent. Each operation therefore
// holds its own keyed entry and removes only that one; the device is busy while
// any entry stands, and the OLDEST is the one named (it is the one to wait for).
namespace {
// Serialize dataset publication and asset deletion so references cannot disappear
// between validation and publication within this server process.
std::mutex                          g_ltx2_training_store_mtx;
std::mutex                          g_video_activity_mtx;
std::map<uint64_t, std::string>     g_video_activity;   // empty == device free
uint64_t                            g_video_activity_next = 1;
std::mutex                          g_pipeline_mtx;
std::map<std::string, json>         g_video_pipelines;
std::map<std::string, std::vector<std::string>> g_pipeline_events;
// Pipelines hydrated from PostgreSQL this process. Without this, every GET
// after a restart re-appended the persisted event history into the live SSE
// queue and clients replayed the whole past on each reload.
std::set<std::string>               g_pipeline_hydrated;

// One helper for BOTH the workflow callback events and the local worker's
// lifecycle events: append to the SSE queue, mirror into the persisted
// workflow_events history (capped), and save the document. Previously the
// local worker pushed only to the live queue, so a restart lost every
// workflow.started / segment.* event the local backend had produced.
static void pipeline_push_event(server_db_ctx * db, const std::string & id,
                                const json & event) {
    const std::string text = event.dump();
    json snapshot;
    {
        std::lock_guard<std::mutex> lock(g_pipeline_mtx);
        g_pipeline_events[id].push_back(text);
        auto it = g_video_pipelines.find(id);
        if (it == g_video_pipelines.end()) return;
        json & history = it->second["workflow_events"];
        if (!history.is_array()) history = json::array();
        history.push_back(text);
        while (history.size() > 1000) history.erase((size_t) 0);
        snapshot = it->second;
    }
    // Save OUTSIDE the pipeline mutex: a slow or hung DB call must never
    // block every video-pipeline endpoint that shares g_pipeline_mtx.
    db_video_pipeline_save(db, id, snapshot);
}

static std::string semanta_submit_workflow(const json & pipeline, std::string & error) {
    const char * endpoint = std::getenv("LLAMA_SEMANTA_WORKFLOW_URL");
    if (!endpoint || !*endpoint) return {};
    std::string url(endpoint), scheme_host, path = "/";
    const bool https = url.rfind("https://", 0) == 0;
    const std::string prefix = https ? "https://" : "http://";
    if (url.rfind(prefix, 0) != 0) { error = "LLAMA_SEMANTA_WORKFLOW_URL must use http:// or https://"; return {}; }
    scheme_host = url.substr(prefix.size());
    const size_t slash = scheme_host.find('/');
    if (slash == std::string::npos) { error = "Semanta workflow URL must include a path"; return {}; }
    path = scheme_host.substr(slash); scheme_host.resize(slash);
    const size_t colon = scheme_host.rfind(':');
    std::string host = colon == std::string::npos ? scheme_host : scheme_host.substr(0, colon);
    int port = https ? 443 : 80;
    if (host.empty()) { error = "Semanta workflow URL has no host"; return {}; }
    if (colon != std::string::npos) {
        const std::string port_text = scheme_host.substr(colon + 1);
        try { size_t used = 0; port = std::stoi(port_text, &used); if (used != port_text.size() || port < 1 || port > 65535) throw std::invalid_argument("port"); }
        catch (...) { error = "Semanta workflow URL has an invalid port"; return {}; }
    }
    if (https) { error = "HTTPS Semanta endpoints require a TLS-enabled client build; use HTTP or configure the TLS client adapter"; return {}; }
    httplib::Client cli(host, port); cli.set_connection_timeout(5); cli.set_read_timeout(15);
    httplib::Headers headers;
    if (const char * token = std::getenv("LLAMA_SEMANTA_WORKFLOW_TOKEN")) headers.emplace("Authorization", std::string("Bearer ") + token);
    json spec = {{"workflow_type", "llama.staged_video.v1"}, {"pipeline", pipeline}, {"idempotency_key", pipeline.value("id", "") + ":" + std::to_string(pipeline.value("revision", 1))}};
    auto response = cli.Post(path.c_str(), headers, spec.dump(), "application/json");
    if (!response) { error = "Semanta workflow submission failed: " + httplib::to_string(response.error()); return {}; }
    if (response->status < 200 || response->status >= 300) { error = "Semanta workflow submission returned HTTP " + std::to_string(response->status); return {}; }
    json body = json::parse_no_throw(response->body);
    if (body.is_discarded() || !body.is_object()) { error = "Semanta workflow response was not JSON"; return {}; }
    const std::string id = json_value(body, "workflow_id", json_value(body, "id", std::string()));
    if (id.empty()) { error = "Semanta workflow response did not contain workflow_id"; return {}; }
    return id;
}
}

// TYPED READERS, mirroring the ones the training routes use (they are static
// to that file). A missing or null key yields the default and succeeds; a key
// of the wrong JSON type FAILS with a message naming the field. json_value does
// the first half and silently does the wrong thing for the second.
static const char * video_json_type_word(const json & v) {
    if (v.is_string())  return "a string";
    if (v.is_boolean()) return "a boolean";
    if (v.is_array())   return "an array";
    if (v.is_object())  return "an object";
    if (v.is_null())    return "null";
    if (v.is_number())  return "a number";
    return "an unexpected type";
}

static bool video_req_str(const json & b, const char * key, const std::string & def,
                          std::string & out, std::string & err) {
    out = def;
    if (!b.contains(key) || b.at(key).is_null()) { return true; }
    const auto & v = b.at(key);
    if (v.is_string()) { out = v.get<std::string>(); return true; }
    err = std::string("'") + key + "' must be a string, got " + video_json_type_word(v);
    return false;
}

static bool video_req_float(const json & b, const char * key, float def,
                            float & out, std::string & err) {
    out = def;
    if (!b.contains(key) || b.at(key).is_null()) { return true; }
    const auto & v = b.at(key);
    if (v.is_number()) { out = v.get<float>(); return true; }
    err = std::string("'") + key + "' must be a number, got " + video_json_type_word(v);
    return false;
}

// Is anything OTHER than `self` holding the video device, and what does it
// call itself. An unload has to ask this, not video_generation_active(): it
// holds its own claim while it asks, so "is anything registered" is always
// yes, and the question is whether anyone ELSE is.
static bool video_activity_other_holder(uint64_t self, std::string & what) {
    std::lock_guard<std::mutex> lk(g_video_activity_mtx);
    for (const auto & kv : g_video_activity) {
        if (kv.first != self) { what = kv.second; return true; }
    }
    return false;
}

// Is a holder that calls itself exactly `what` registered. The load route asks
// this about unloads only: a second load of the SAME model mid-load must keep
// its documented 202 (that load's thread holds the registry too), and renders
// are already refused by `is_generating` above and re-checked in swap_model.
static bool video_activity_held_by(const std::string & what) {
    std::lock_guard<std::mutex> lk(g_video_activity_mtx);
    for (const auto & kv : g_video_activity) {
        if (kv.second == what) { return true; }
    }
    return false;
}

static uint64_t video_activity_add(const std::string & what) {
    std::lock_guard<std::mutex> lk(g_video_activity_mtx);
    const uint64_t key = g_video_activity_next++;
    g_video_activity.emplace(key, what);
    return key;
}

static void video_activity_remove(uint64_t key) {
    std::lock_guard<std::mutex> lk(g_video_activity_mtx);
    g_video_activity.erase(key);
}

// Re-word an entry that is already held. The claim is taken at handler entry,
// BEFORE the body is parsed, so the model name is not known yet; renaming keeps
// the claim continuous rather than dropping and re-taking it (which would
// reopen the very window this exists to close).
static void video_activity_rename(uint64_t key, const std::string & what) {
    std::lock_guard<std::mutex> lk(g_video_activity_mtx);
    auto it = g_video_activity.find(key);
    if (it != g_video_activity.end()) { it->second = what; }
}

// See the contract in server-video.h.
bool video_generation_active(std::string & what) {
    std::lock_guard<std::mutex> lk(g_video_activity_mtx);
    if (g_video_activity.empty()) { what.clear(); return false; }
    what = g_video_activity.begin()->second;   // lowest key == oldest
    return true;
}

// Removes its own entry on EVERY exit path, for the same reason
// video_slot_guard exists: a stranded entry here would refuse every training
// job for the life of the process.
struct video_activity_guard {
    uint64_t key;
    explicit video_activity_guard(const std::string & what) : key(video_activity_add(what)) {}
    ~video_activity_guard() { if (key != 0) { video_activity_remove(key); } }
    video_activity_guard(const video_activity_guard &) = delete;
    video_activity_guard & operator=(const video_activity_guard &) = delete;

    void rename(const std::string & what) const { video_activity_rename(key, what); }
    // Step off the device for a phase that needs other models (the vision
    // audit loads the chat model), then take it back for re-renders.
    void step_off() { if (key != 0) { video_activity_remove(key); key = 0; } }
    void step_on(const std::string & what) { if (key == 0) { key = video_activity_add(what); } }

    // Hand the entry to something that outlives this scope (the async loader
    // thread). The guard stops owning it; the new owner MUST remove it.
    uint64_t release() { const uint64_t k = key; key = 0; return k; }
};



// Constants
//
// MAX_FRAMES_PER_REQUEST is the ceiling for architectures that generate a clip
// in ONE pass: every frame is in the attention window at once, so the cost is
// superlinear and 128 is already generous. LTX-2.5 is different -- long clips
// are generated as segments and joined (see LTX2_LONG_SEGMENT_FRAMES), so its
// ceiling is the one the library reports from
// llama_video_diffusion_max_frames (2881 frames,
// 120 s). Applying LTX-2.5's ceiling to the others would accept a request that
// cannot finish; applying theirs to LTX-2.5 would reject a request that can.
static constexpr int MAX_FRAMES_PER_REQUEST = 128;

// Re-stamp a pipeline's checkpoint (and reference) urls with the CURRENT
// content hash of their stored bytes. The checkpoint route is served
// "Cache-Control: immutable", which is only honest while the url changes with
// the bytes; "Regenerate" rewrites checkpoint.png under the same artifact id,
// so a url without the hash pins the browser to the first render for a year
// (2026-09-25, "doesn't seem to be changing anything at all for me").
// Refreshing on read also repairs records persisted before the fix.
static void refresh_checkpoint_urls(json & pipeline,
                                    const std::shared_ptr<server_video_artifacts> & artifacts) {
    if (!artifacts) return;
    auto restamp = [&artifacts](json & row, const char * url_key) {
        if (!row.is_object()) return;
        const std::string id = json_value(row, "artifact_id",
            json_value(row, "id", std::string()));
        if (id.empty()) return;
        // A url is only published for an artifact that EXISTS. A checkpoint
        // that has never been generated has no png; stamping one would hand
        // the UI a link that 404s ("broken image" cards for pending rows).
        const std::string version = artifacts->png_version(id);
        if (version.empty()) { row.erase(url_key); return; }
        row[url_key] = server_video_artifacts::checkpoint_url(id, version);
    };
    // Every still and clip also gets a versioned thumbnail_url, so the page
    // renders small cached previews and fetches full media only on demand.
    auto thumb_still = [&artifacts](json & row) {
        if (!row.is_object()) return;
        const std::string id = json_value(row, "artifact_id", json_value(row, "id", std::string()));
        const std::string version = id.empty() ? std::string() : artifacts->png_version(id);
        if (version.empty()) { row.erase("thumbnail_url"); return; }
        row["thumbnail_url"] = server_video_artifacts::checkpoint_thumbnail_url(id, version);
    };
    auto thumb_clip = [&artifacts](json & row) {
        if (!row.is_object()) return;
        const std::string id = json_value(row, "artifact_id", std::string());
        const std::string version = id.empty() ? std::string() : artifacts->video_version(id);
        if (version.empty()) { row.erase("thumbnail_url"); return; }
        row["thumbnail_url"] = server_video_artifacts::thumbnail_url(id, version);
    };
    if (pipeline.contains("checkpoints") && pipeline["checkpoints"].is_array())
        for (auto & cp : pipeline["checkpoints"]) { restamp(cp, "artifact_url"); thumb_still(cp); }
    if (pipeline.contains("references") && pipeline["references"].is_array())
        for (auto & ref : pipeline["references"]) { restamp(ref, "url"); thumb_still(ref); }
    if (pipeline.contains("segments") && pipeline["segments"].is_array())
        for (auto & seg : pipeline["segments"]) thumb_clip(seg);
    if (pipeline.contains("full_video") && pipeline["full_video"].is_object()) thumb_clip(pipeline["full_video"]);
}

// Nearest index below "from" whose checkpoint already has a rendered still --
// the frame a new render should chain from. "from" itself is skipped (it is
// being regenerated). Returns "from" when nothing prior is ready, which the
// caller reads as "no chain anchor".
// The mp4 a /v1/videos/generations response carries: inline b64_json, or
// the retained artifact its url names. Empty when neither is present.
static std::string pipeline_response_mp4(const server_http_res & res, const server_video_artifacts * artifacts) {
    json doc = json::parse_no_throw(res.data);
    if (doc.is_discarded() || !doc.contains("data") || !doc["data"].is_array() || doc["data"].empty()) return std::string();
    const json & v = doc["data"][0];
    std::string out;
    const std::string b64 = json_value(v, "b64_json", std::string());
    if (!b64.empty()) {
        try { out = base64::decode(b64); } catch (...) { out.clear(); }
        return out;
    }
    if (artifacts && v.contains("artifact") && v["artifact"].is_object()) {
        const std::string aurl = json_value(v["artifact"], "url", std::string());
        const size_t a = aurl.find("generations/"), b = aurl.find("/artifacts/");
        if (a != std::string::npos && b != std::string::npos && b > a + 12)
            artifacts->read(aurl.substr(a + 12, b - a - 12), out);
    }
    return out;
}

// Frame-to-frame coherence of a rendered segment: the largest mean absolute
// RGB change between consecutive frames at 96x54, over the first 16 changes
// (`head`) and over the whole clip (`peak`). -1/-1 when it cannot be decoded.
// See the coherence gate in the render worker for what the numbers mean.
struct segment_jumps { float head = -1.0f, peak = -1.0f; };
// d[k] = mean |frame k+1 - frame k| over RGB at 96x54. Empty when undecodable.
static std::vector<float> pipeline_segment_diffs(const std::string & mp4) {
    std::vector<float> d;
    if (mp4.empty()) return d;
    std::error_code ec;
    const auto path = std::filesystem::temp_directory_path(ec) /
        ("vp-join-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".mp4");
    { std::ofstream f(path, std::ios::binary); if (!f) return d; f.write(mp4.data(), (std::streamsize) mp4.size()); }
    const int W = 96, H = 54;
    const std::string cmd = "ffmpeg -hide_banner -loglevel error -i '" + path.string() +
        "' -vf scale=" + std::to_string(W) + ":" + std::to_string(H) + " -f rawvideo -pix_fmt rgb24 - 2>/dev/null";
    std::vector<unsigned char> buf;
#ifdef _WIN32
    if (FILE * pipe = _popen(cmd.c_str(), "rb")) {
#else
    if (FILE * pipe = popen(cmd.c_str(), "r")) {
#endif
        unsigned char chunk[65536];
        size_t n;
        while ((n = fread(chunk, 1, sizeof(chunk), pipe)) > 0) buf.insert(buf.end(), chunk, chunk + n);
#ifdef _WIN32
        _pclose(pipe);
#else
        pclose(pipe);
#endif
    }
    std::filesystem::remove(path, ec);
    const size_t fb = (size_t) W * H * 3;
    const size_t frames = buf.size() / fb;
    for (size_t k = 0; k + 1 < frames; k++) {
        double sum = 0.0;
        for (size_t i = 0; i < fb; i++) sum += std::abs((int) buf[k * fb + i] - (int) buf[(k + 1) * fb + i]);
        d.push_back((float) (sum / (double) fb));
    }
    return d;
}
static segment_jumps pipeline_segment_jumps(const std::string & mp4) {
    segment_jumps out;
    const std::vector<float> d = pipeline_segment_diffs(mp4);
    if (d.empty()) return out;
    out.head = out.peak = 0.0f;
    for (size_t k = 0; k < d.size(); k++) {
        out.peak = std::max(out.peak, d[k]);
        if (k < 16) out.head = std::max(out.head, d[k]);
    }
    return out;
}

// A PNG fitted to exactly w x h: scaled to cover, then centre-cropped (the
// same rule the conditioning path uses for aspect). Keyframe images must match
// the render size exactly, and checkpoint stills come back at the edit route's
// reference geometry, not the canvas. Empty on failure.
static std::string pipeline_fit_png(const std::string & png, int w, int h) {
    if (png.empty() || w <= 0 || h <= 0) return std::string();
    std::error_code ec;
    const auto dir = std::filesystem::temp_directory_path(ec) /
        ("vp-fit-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir, ec);
    { std::ofstream f(dir / "in.png", std::ios::binary); f.write(png.data(), (std::streamsize) png.size()); }
    const std::string W = std::to_string(w), H = std::to_string(h);
    const std::string cmd = "ffmpeg -hide_banner -loglevel error -y -i '" + (dir / "in.png").string() +
        "' -vf scale=" + W + ":" + H + ":force_original_aspect_ratio=increase,crop=" + W + ":" + H +
        " -frames:v 1 '" + (dir / "out.png").string() + "' 2>/dev/null";
    const int rc = std::system(cmd.c_str());
    std::string out;
    if (rc == 0) {
        std::ifstream f(dir / "out.png", std::ios::binary);
        out.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }
    std::filesystem::remove_all(dir, ec);
    return out;
}

static void drain_stream_body(server_http_res_ptr & res);

// ── VISION AUDIT OF ONE RENDERED SEGMENT ──────────────────────────────────
//
// The frame-difference gate catches smears and white-outs; it cannot see a
// sword that bends, doubles or vanishes, a third fighter, or a shot that
// shows the wrong action, and those were what made the 1280x704 films read
// as "incoherent weapons/shots". The chat model has vision (mmproj): the
// first, middle and last frames of the segment go to it with the shot's own
// prompt, and it answers per frame. Verified manually before
// wiring: a whited-out clash frame came back swords_visible=false with the
// white-out named, a clean two-shot came back clean.
//
// Returns {"pass": bool, "frames": [...], "reason": str}. An unanswerable
// audit (no frames, no JSON) PASSES with a reason: the audit may only ever
// cause a re-render, never fail a pipeline on its own.
static json pipeline_audit_segment(const server_http_context::handler_t & chat,
                                   const std::string & chat_model,
                                   const std::string & mp4, const std::string & shot_prompt) {
    json out = {{"pass", true}, {"frames", json::array()}, {"reason", ""}};
    if (!chat || mp4.empty()) { out["reason"] = "audit unavailable"; return out; }
    std::error_code ec;
    const auto dir = std::filesystem::temp_directory_path(ec) /
        ("vp-audit-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir, ec);
    const auto clip = dir / "clip.mp4";
    { std::ofstream f(clip, std::ios::binary); f.write(mp4.data(), (std::streamsize) mp4.size()); }
    // WHICH FRAMES: the first, the last, and the three moments of fastest
    // motion (at least 8 frames apart). Fixed first/middle/last samples let a
    // six-frame white-out at frames 42-47 pass (vp-1413935394888487 segment
    // 6); degradation lives where the motion is.
    const std::vector<float> diffs = pipeline_segment_diffs(mp4);
    const int n_all = (int) diffs.size() + 1;
    // Every 12th frame (start, the n-th frames, and the end: 9 frames on a
    // 97-frame shot) plus the two fastest-motion frames that are at least 4
    // frames from those. Five frames (first, last, three peaks) let
    // single-beat defects between samples through.
    std::vector<int> picks;
    for (int f = 0; f < n_all; f += 12) picks.push_back(f);
    if (n_all > 1 && picks.back() != n_all - 1) picks.push_back(n_all - 1);
    {
        std::vector<int> order(diffs.size());
        for (size_t k = 0; k < order.size(); k++) order[k] = (int) k;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return diffs[(size_t) a] > diffs[(size_t) b]; });
        int added = 0;
        for (int k : order) {
            if (added >= 2) break;
            const int f = k + 1;
            bool is_far = true;
            for (int p : picks) is_far = is_far && std::abs(f - p) >= 4;
            if (is_far) { picks.push_back(f); added++; }
        }
    }
    std::sort(picks.begin(), picks.end());
    std::string sel;
    for (int f : picks) sel += (sel.empty() ? "" : "+") + std::string("eq(n\\,") + std::to_string(f) + ")";
    const std::string cmd = "ffmpeg -hide_banner -loglevel error -i '" + clip.string() +
        "' -vf \"select='" + sel + "',scale=640:-2\" -fps_mode passthrough -q:v 3 '" +
        (dir / "f%d.jpg").string() + "' 2>/dev/null";
    const int rc = std::system(cmd.c_str());
    (void) rc;
    json content = json::array();
    int n_frames = 0;
    for (int i = 1; i <= (int) picks.size(); i++) {
        std::ifstream f(dir / ("f" + std::to_string(i) + ".jpg"), std::ios::binary);
        if (!f) continue;
        std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (bytes.empty()) continue;
        content.push_back({{"type", "text"}, {"text", "Frame " + std::to_string(picks[(size_t) (i - 1)]) + " of " + std::to_string(n_all) + ":"}});
        content.push_back({{"type", "image_url"}, {"image_url", {{"url", "data:image/jpeg;base64," + base64::encode(bytes)}}}});
        n_frames++;
    }
    std::filesystem::remove_all(dir, ec);
    if (n_frames == 0) { out["reason"] = "no frames decoded"; return out; }
    // FACTS, NOT VERDICTS. The first version asked for corrupted/weapons_ok
    // booleans and a 0-10 score, and on vp-1428767978717872 it passed 15 of
    // 16 segments with 9s and 10s while one showed Akane dissolving into a
    // red smear, one an unsliced lantern and a colour blob, and one Kuro's
    // mask still on when the shot said it was gone. Asked instead to DESCRIBE
    // each frame, list rendering defects, and state each visible character's
    // sword, with the pass rule applied here, it failed exactly the known-bad
    // segments of that film and of vp-1418853717313831 (5 of 5) and passed the
    // known-good ones (5 of 5). Deliberate effects (speed lines, motion blur
    // on a fast blade, sparks, dust) are named as not-defects: without that
    // it failed every clean action shot of a retro-style film.
    content.push_back({{"type", "text"}, {"text",
        "You are a strict animation QC checker. The images are frames from ONE 4-second shot of a 2D anime sword duel, each labelled with its frame number. "
        "The shot was written as:\n\"\"\"\n" + shot_prompt + "\n\"\"\"\n"
        "For EACH frame, in order: first write `description`, a plain literal description of what is actually drawn (who is visible, their pose, where each sword is). "
        "Then list `artifacts`: rendering DEFECTS only: a melted, dissolving or half-transparent figure, a body smeared into the background, a colour blob, double exposure (two poses overlaid), "
        "garbled or noisy texture, a white-out that hides the characters, a missing or extra limb, a face that is distorted. "
        "Deliberate animation effects are NOT defects and must not be listed: speed lines, motion-blur streaks on a fast blade or limb, sparks, dust, petals, depth-of-field background blur. "
        "Empty list if there are no defects. "
        "Then `characters`: one entry per character VISIBLE in the frame, with the state of that character's sword (\"out of frame\" when the framing crops it away, \"lying on the ground\" when it rests on the ground, \"missing\" only when the hands or body where it should be are visible and it is nowhere). "
        "Then `framing_as_written`: false when the camera framing of this frame is NOT the one on the shot's Camera line "
        "(for example a close-up of only a blade or a hand when the shot is a medium two-shot, or the characters cut out of frame), "
        "which means the clip cut away to a different shot. "
        "Then `action_match` 0-10: how closely the frame matches what the shot says should be happening at that moment "
        "(frame 0 = the Opening frame, the last frame = the final beat; in between follow the beats). "
        "Then `props`: for every object that an Action beat of the shot DOES something to (slices, knocks over, lands on; for example a stone lantern that gets sliced), one entry; "
        "scenery that is only mentioned (the moon, the pagoda, the sky, the courtyard, petals) is NOT a prop. `seen` = what that object actually looks like in this frame "
        "(material, shape, state), `as_written` = true only if it is the same kind of object, made of the same material, in the state the shot says it should be in at this moment "
        "(e.g. already sliced after the beat that slices it). Empty list if the shot names no props. "
        "`mismatch`: what differs from the written shot, or empty. Do not be generous: a frame with any defect or a wrong sword state is a failure."}});
    json body = {{"messages", json::array({ json{{"role", "user"}, {"content", content}} })},
                 {"stream", false}, {"temperature", 0.0}, {"max_tokens", 4000},
                 {"chat_template_kwargs", {{"enable_thinking", false}}}};
    body["json_schema"] = json::parse(R"({"type":"object","properties":{"frames":{"type":"array","items":{"type":"object","properties":{"frame":{"type":"integer"},"description":{"type":"string"},"artifacts":{"type":"array","items":{"type":"string"}},"characters":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"sword":{"type":"string","enum":["held in hand","sheathed","out of frame","lying on the ground","missing","broken or bent","floating","duplicated","merged with body"]}},"required":["name","sword"]}},"props":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"as_written":{"type":"boolean"},"seen":{"type":"string"}},"required":["name","as_written","seen"]}},"framing_as_written":{"type":"boolean"},"action_match":{"type":"integer"},"mismatch":{"type":"string"}},"required":["frame","description","artifacts","characters","props","framing_as_written","action_match","mismatch"]}}},"required":["frames"]})");
    if (!chat_model.empty()) body["model"] = chat_model;
    static const std::function<bool()> never = [] { return false; };
    server_http_req req{{}, {}, "/v1/chat/completions", {}, body.dump(), {}, never};
    auto res = chat(req);
    drain_stream_body(res);
    if (!res || res->status < 200 || res->status >= 300) { out["reason"] = "audit chat call failed"; return out; }
    json doc = json::parse_no_throw(res->data);
    std::string text;
    if (!doc.is_discarded() && doc.contains("choices") && doc["choices"].is_array() && !doc["choices"].empty())
        text = json_value(doc["choices"][0]["message"], "content", std::string());
    const size_t brace = text.find('{');
    json verdict = brace == std::string::npos ? json() : json::parse_no_throw(text.substr(brace));
    if (verdict.is_discarded() || !verdict.is_object() || !verdict.contains("frames") || !verdict["frames"].is_array()) {
        out["reason"] = "audit answer was not JSON"; return out;
    }
    out["frames"] = verdict["frames"];
    std::string reason;
    auto fail = [&](const json & fr, const std::string & why) {
        out["pass"] = false;
        reason += (reason.empty() ? "" : "; ") + std::string("frame ") + std::to_string(json_value(fr, "frame", -1)) + ": " + why;
    };
    for (const auto & fr : verdict["frames"]) {
        const json arts = json_value(fr, "artifacts", json::array());
        if (arts.is_array() && !arts.empty()) fail(fr, "defect " + arts.dump());
        for (const auto & c : json_value(fr, "characters", json::array())) {
            const std::string sw = json_value(c, "sword", std::string("held in hand"));
            // "lying on the ground" passes: the disarm beat of vp-1456745505085562
            // segment 12 (ninjato knocked onto the stones, as written) failed
            // three rounds as "missing". A script-aware per-character flag was
            // tried and dropped: the model marked a real missing katana as
            // as-written, and keyword matching read "he drops" (a jump) as a
            // disarm. Calibrated: disarm shot passes, v7 segment 7's real
            // missing katana fails, clean shots pass.
            if (sw != "held in hand" && sw != "sheathed" && sw != "out of frame" && sw != "lying on the ground") fail(fr, json_value(c, "name", std::string("?")) + " sword " + sw);
        }
        for (const auto & pr : json_value(fr, "props", json::array())) {
            if (!json_value(pr, "as_written", true))
                fail(fr, "prop " + json_value(pr, "name", std::string("?")) + " is " + json_value(pr, "seen", std::string()));
        }
        // An internal cut: vp-1451374756315167 segment 1 ended on a blade
        // close-up inside a medium two-shot and the defect/sword checks all
        // passed it. Calibrated offline: fails that segment's two cut-away
        // frames, passes five clean shots of the same film.
        if (!json_value(fr, "framing_as_written", true)) fail(fr, "framing is not the shot's camera (cut away)");
        if (json_value(fr, "action_match", 10) < 5) fail(fr, "off-script: " + json_value(fr, "mismatch", std::string()));
    }
    out["reason"] = reason;
    return out;
}

// THE SHOT'S CONTINUITY, SPOKEN. The planner writes lighting and location
// per shot ("Moonlight, cool blue tones" / "Temple courtyard") and nothing
// read them, so a shot prompt that forgot to say "night" drew a daylit still
// in the middle of a night duel (vp-1411039911867289, 2026-09-29). Appended
// to every checkpoint and segment prompt; the validator's placeholder
// "consistent" carries no information and is skipped.
static std::string continuity_suffix(const json & continuity) {
    if (!continuity.is_object()) return std::string();
    std::string out;
    for (const char * key : {"lighting", "location"}) {
        const std::string v = json_value(continuity, key, std::string());
        if (v.empty() || v == "consistent") continue;
        out += std::string(out.empty() ? "" : " ") + (key[1] == 'i' ? "Lighting: " : "Location: ") + v + ".";
    }
    return out.empty() ? out : "\n" + out;
}

static size_t checkpoint_prior_ready_index(const std::vector<json> & checkpoints, size_t from) {
    for (size_t back = from; back-- > 0; )
        if (json_value(checkpoints[back], "status", std::string()) == "ready" &&
            checkpoints[back].contains("artifact_id"))
            return back;
    return from;
}


// The frame list reported by /v1/videos/status enumerates the WHOLE accepted
// set, up to the loaded model's own ceiling.
//
// It capped at 128 when that was every architecture's ceiling. It cannot now:
// LTX-2.5 accepts up to 2881. (Historically one third of the 1+8k counts were
// also refused for an audio-grid rounding defect; that arithmetic was fixed in
// 5d24d0122 and every 1+8k count is accepted again -- the enumeration below
// still asks the validator rather than assuming, so any future exclusion
// flows through automatically.) A UI building a stepper from a truncated list
// would offer counts the server refuses and hide the ones it accepts. ~360
// integers is a few kB in a status poll, which is the cheaper side of that
// trade.
//
// `valid_up_to` echoes the bound actually enumerated so a client can tell a
// complete list from a truncated one without inferring it from the last entry.
static constexpr int VIDEO_BLOCK_SIZE = 8;
static constexpr int MIN_DIMENSION = 64;
static constexpr int MAX_DIMENSION = 2048;
static constexpr int MIN_FRAMES = 1;
static constexpr int MAX_FPS = 60;

// ── WHAT `valid_up_to` SAYS WHEN NOTHING IS VALID ──────────────────────────
//
// Phase 4, review finding 20. `valid_up_to` fell back to MIN_FRAMES -- 1 --
// whenever the enumeration came back empty, while `valid` was `[]`. Two fields
// of ours answering the same question differently is the Phase-1 F2 defect
// exactly, and the live-memory trim added in Phase 3 made it newly REACHABLE:
// a busy GPU can now legitimately trim the list to nothing, and the payload
// then said "you may ask for up to 1 frame" next to a list containing no
// counts at all -- including no 1.
//
// Zero is the honest answer, and it is not a magic number: it is the count of
// frames that fit, which is what the field means. A client comparing
// `valid_up_to` against a requested count gets a refusal for every count, which
// is the truth; a client rendering it gets a number it can say out loud.
//
// One expression, used at every site, so the fallback cannot be spelled two
// ways again.
static constexpr int NO_FRAMES_FIT = 0;

// A training job owns the GPU while it runs, so the video generation endpoints
// refuse rather than queue behind it -- exactly as /v1/images/* do. A video
// render started mid-training competes for the same VRAM the training memory
// gate measured as free, and that estimate already under-predicts.
static server_http_res_ptr video_training_busy(const std::string & job_id) {
    auto res = std::make_unique<server_http_res>();
    res->status = 503;
    res->data = safe_json_to_str(json{{"error", {
        {"message", "training job " + job_id + " holds the GPU"},
        {"type",    "server_error"},
        {"code",    "training_in_progress"},
    }}});
    return res;
}

// Router-mode chat/image/video handlers return streaming proxy responses: the
// body chunks arrive through res->next() while res->data stays empty. The
// pipeline calls these handlers internally and needs the whole body to parse,
// so drain any stream into data before the caller looks at it.
static void drain_stream_body(server_http_res_ptr & res) {
    if (!res || !res->next) return;
    std::string chunk;
    while (res->next(chunk)) res->data += chunk;
    res->next = nullptr;
}

// ── STORYBOARD PLANNING ────────────────────────────────────────────────────
//
// One implementation serves both "make me a plan" and "change the plan",
// because the two differ only in what the conversation already contains. The
// chat model is asked for a strict JSON storyboard; the answer is clipped,
// re-timed and coverage-checked HERE, then handed to the same manual-plan
// handler a hand-written plan uses. The model's timestamps and counts are
// suggestions to the validator, never the source of truth.
json server_video_routes::pipeline_snapshot(const std::string & id) {
    std::lock_guard<std::mutex> lock(g_pipeline_mtx);
    auto it = g_video_pipelines.find(id);
    if (it != g_video_pipelines.end()) return it->second;
    json persisted = db_video_pipeline_get(db, id);
    if (!persisted.is_null()) g_video_pipelines[id] = persisted;
    return persisted;
}

server_http_res_ptr server_video_routes::plan_pipeline_with_chat(
        const std::string & id,
        const json & history,
        const json & body,
        const std::function<bool()> & should_stop,
        bool replace_history) {
    json pipeline = pipeline_snapshot(id);
    if (pipeline.is_null()) return make_error("pipeline not found", 404);
    const std::string description = pipeline.value("description", std::string());
    const double duration = pipeline.value("duration_seconds", 10.0);
    std::string ref_note;
    if (pipeline.contains("references") && pipeline["references"].is_array() && !pipeline["references"].empty()) {
        // Just the names: a parenthetical after each label ("(provided as a
        // reference image)") was copied verbatim into every shot prompt.
        ref_note = "\nReference subjects, each with an attached reference image: ";
        bool first_ref = true;
        for (const auto & r : pipeline["references"]) { ref_note += (first_ref ? "" : ", ") + r.value("label", "ref"); first_ref = false; }
        ref_note += ". Name them in every prompt that shows them.";
    }
    json system = {
        {"role", "system"},
        {"content",
         "You are a storyboard planner for staged video generation. Reply with ONLY a JSON object, no prose, no code fences:\n"
         // Small models copy the example verbatim: a hardcoded 5 here made a
         // 6-second plan come back as a single 0-5 shot. Mirror the real
         // duration instead, capped at the 4-second shot length the rules ask for.
         "{\"shots\": [{\"start_seconds\": 0, \"end_seconds\": " + std::to_string(std::min(duration, 4.0)) + ", \"prompt\": \"image prompt for the checkpoint at this time\", \"negative_prompt\": \"blurry, flicker, malformed motion\", \"continuity\": {\"subject\": \"...\", \"lighting\": \"...\", \"location\": \"...\"}, \"checkpoint_count\": 1, \"transition\": \"continue\"}]}\n"
         "Rules: shots must cover 0 to " + std::to_string(duration) + " seconds in order with no gaps or overlaps; 1 to 32 shots; each shot at most 4 seconds (the renderer's segment length), one distinct beat per shot, because a longer shot renders as several 4-second parts that all share its one prompt and replay its action; checkpoint_count 1 to 16 (fewer is better); prompts describe single still frames that keep the same characters, wardrobe, and style across shots; every prompt restates each visible character's appearance and says how many people are in frame, and a close-up shows only one person; for action, each shot describes ONE clear physical move (a slash, a block, a dodge), names each character's weapon and says it stays in their hand, and avoids particle-heavy effects such as lightning, fire or explosions, which the video model smears into noise; a \"continue\" shot keeps the previous shot's framing and says who stays on which side, because a continue prompt that restages the scene makes the model cut away from the carried frames; write EVERY prompt in exactly this layout: a first line starting \"Style:\" (the art style), a line starting \"Camera:\" (shot size, angle, lens and camera movement), a line starting \"Opening frame:\" (who stands where, their pose, and where each weapon is), then a line starting \"Action:\" with four beats \"0-1s: ...; 1-2s: ...; 2-3s: ...; 3-4s: ...\", each beat naming both characters' movement and exactly where each blade is and which way it moves; keep each prompt under 170 words; frame fights as side-on or front two-shots, singles, or wide shots, never over-the-shoulder or with a character seen from behind in the foreground (the renderer drops the foreground character mid-shot); name every prop with its material and form each time it appears (\"a waist-high grey STONE lantern\", never just \"the lantern\") and put it in the Opening frame line with its position; transition is \"cut\" when a shot opens on a new camera angle or framing (it starts fresh from its own checkpoint still) and \"continue\" when it flows on from the previous shot's last frame."}};
    // The conversation: the stored turns (if any) then the initial request or
    // the user's revision, with the duration restated in the newest turn
    // because some models weight instructions there more heavily than in the
    // system block.
    // A revision needs to see the plan it is changing, or it will invent a
    // new one from the description alone and the user's "make shot 2 a
    // close-up" has nothing to point at. It rides in the ONE leading system
    // message: a second system turn after the history made Qwen's template
    // raise "System message must be at the beginning", so every revise on the
    // default planner came back 502 "chat planning failed" (2026-09-29).
    if (!history.empty() && pipeline.contains("shots") && pipeline["shots"].is_array() && !pipeline["shots"].empty()) {
        system["content"] = system["content"].get<std::string>() + "\n\nThe current storyboard is:\n" + pipeline["shots"].dump() + "\nApply the user's requested changes to it and return the full, updated storyboard. Keep the total duration at exactly " + std::to_string(duration) + " seconds." + ref_note;
    }
    json messages = json::array();
    messages.push_back(system);
    if (history.is_array()) for (const auto & turn : history) messages.push_back(turn);
    if (history.empty()) {
        messages.push_back({{"role", "user"}, {"content", "Plan this video (exactly " + std::to_string(duration) + " seconds):\n" + description + ref_note}});
    }
    json chat_body = {{ "messages", messages }, { "stream", false }, { "cache_prompt", true }};
    chat_body["max_tokens"] = body.contains("max_tokens") && body["max_tokens"].is_number() ? body["max_tokens"] : json(12000);
    chat_body["chat_template_kwargs"] = json{{"enable_thinking", false}};
    // Constrain the answer structurally: earlier free-text runs came back as
    // fenced markdown or a prose object, and a schema keeps the model inside the
    // shots shape so the validator checks content, not format.
    chat_body["json_schema"] = json::parse(R"({"type":"object","properties":{"shots":{"type":"array","items":{"type":"object","properties":{"start_seconds":{"type":"number"},"end_seconds":{"type":"number"},"prompt":{"type":"string"},"negative_prompt":{"type":"string"},"continuity":{"type":"object"},"checkpoint_count":{"type":"integer"},"transition":{"type":"string","enum":["continue","cut"]}},"required":["start_seconds","end_seconds","prompt"]}}},"required":["shots"]})");
    // Structured plans want reproducibility: greedy sampling made three
    // consecutive runs emit a valid, duration-covering plan, while sampled runs
    // trimmed the final shot short enough to fail the coverage rule.
    chat_body["temperature"] = body.contains("temperature") && body["temperature"].is_number() ? body["temperature"] : json(0.0);
    // Model precedence: the request wins, then the pipeline's pinned planner,
    // then the server's default chat model.
    std::string chat_model = json_value(body, "model", std::string());
    if (chat_model.empty()) chat_model = pipeline.value("chat_model", std::string());
    if (!chat_model.empty()) chat_body["model"] = chat_model;
    server_http_req chat_req{{}, {}, "/v1/chat/completions", {}, chat_body.dump(), {}, should_stop};
    auto chat_res = chat_generator(chat_req);
    drain_stream_body(chat_res);
    if (!chat_res || chat_res->status < 200 || chat_res->status >= 300) return make_error("chat planning failed", 502);
    json chat_doc = json::parse_no_throw(chat_res->data);
    std::string content;
    if (!chat_doc.is_discarded() && chat_doc.contains("choices") && chat_doc["choices"].is_array() && !chat_doc["choices"].empty()) {
        const json & choice = chat_doc["choices"][0];
        if (choice.contains("message") && choice["message"].contains("content") && choice["message"]["content"].is_string()) content = choice["message"]["content"].get<std::string>();
    }
    if (content.empty()) return make_error("chat planning returned no content", 502);
    // Strip a markdown fence if the model added one anyway.
    static const std::string fence = "```";
    if (content.rfind(fence, 0) == 0) { const size_t first = content.find('\n'); if (first != std::string::npos) content = content.substr(first + 1); const size_t fence_end = content.rfind(fence); if (fence_end != std::string::npos) content = content.substr(0, fence_end); }
    const size_t brace = content.find('{');
    if (brace != std::string::npos) content = content.substr(brace);
    json plan = json::parse_no_throw(content);
    if (plan.is_discarded() || !plan.is_object() || !plan.contains("shots") || !plan["shots"].is_array() || plan["shots"].empty() || plan["shots"].size() > 32)
        return make_error("chat model did not return a usable shots plan", 502);
    // Clip once with the loop-local cursor; the raw model output can list shot
    // starts past the duration, so the vector must shrink as well.
    std::vector<json> clipped;
    double cursor = 0.0; int total_checkpoints = 0;
    for (auto & shot : plan["shots"]) {
        if (!shot.is_object()) return make_error("each planned shot must be an object", 502);
        const double start = json_value(shot, "start_seconds", -1.0);
        double end = json_value(shot, "end_seconds", -1.0);
        if (start < 0 || end < 0 || end <= start) return make_error("planned shot times must be ordered and non-empty", 502);
        // Small models repeat the example's times, so later shots can restate a
        // range an earlier one already covered. A partially overlapping tail is
        // salvageable: drop it and rely on the final extension below to restore
        // full coverage.
        if (start < cursor - 0.01) continue;
        // Models with a fixed shot length ignore the requested duration, so clip
        // anything past it. If that empties a shot, drop it.
        if (start >= duration) break;
        if (end > duration) shot["end_seconds"] = end = duration;
        // START, MIDDLE AND END STILLS PER SHOT by default. One opening still
        // per shot left the render nothing to aim the rest of the shot at; the
        // middle and end stills become keyframes (cut shots) and references.
        // `checkpoints_per_shot` on the pipeline overrides (1-16).
        {
            const int per_shot = std::max(1, std::min(16, (int) pipeline.value("checkpoints_per_shot", 3)));
            if (json_value(shot, "checkpoint_count", 1) < per_shot) shot["checkpoint_count"] = per_shot;
        }
        total_checkpoints += json_value(shot, "checkpoint_count", 1);
        cursor = end;
        if (!shot.contains("prompt") || !shot["prompt"].is_string() || shot["prompt"].get<std::string>().empty())
            shot["prompt"] = description;
        if (!shot.contains("negative_prompt") || !shot["negative_prompt"].is_string())
            shot["negative_prompt"] = "blurry, flicker, malformed motion";
        if (!shot.contains("continuity") || !shot["continuity"].is_object())
            shot["continuity"] = json{{"subject", description}, {"lighting", "consistent"}, {"location", "consistent"}};
        // AFTER the defaults: pushing first copied the shot before they were
        // filled in, so a planned shot with no prompt kept no prompt.
        clipped.push_back(shot);
    }
    plan["shots"] = clipped;
    if (cursor < duration - 0.5) {
        // A wrong-but-well-formed plan is a model problem, not a client problem;
        // the log line names exactly what was generated so the prompt or the
        // validator can be fixed against real evidence.
        SRV_WRN("video pipeline %s: planner content failed coverage (cursor %.2f of %.2f): %s\n", id.c_str(), cursor, duration, content.c_str());
        return make_error("planned shots must cover the full " + std::to_string(duration) + " seconds", 502);
    }
    // If the model undershot, extend the last shot to the exact duration instead
    // of failing: coverage matters more than the model's timing.
    if (cursor != duration && !clipped.empty()) clipped.back()["end_seconds"] = duration;
    if (total_checkpoints > 64) return make_error("planned checkpoints exceed the 64-image budget", 502);

    // Persist the transcript so a revise after navigation or a restart still
    // has the conversation that produced the current plan. The assistant turn
    // stores the validated storyboard, not the raw model text, so the next
    // revision is grounded in what was actually applied.
    {
        std::lock_guard<std::mutex> lock(g_pipeline_mtx);
        auto it = g_video_pipelines.find(id);
        if (it != g_video_pipelines.end()) {
            json stored = replace_history ? json::array() : it->second.value("plan_messages", json::array());
            if (!stored.is_array()) stored = json::array();
            if (history.is_array()) for (const auto & turn : history) stored.push_back(turn);
            stored.push_back({{"role", "assistant"}, {"content", "Updated storyboard: " + plan["shots"].dump()}});
            it->second["plan_messages"] = stored;
            db_video_pipeline_save(db, id, it->second);
        }
    }
    // Reuse the manual-plan handler verbatim: validated shots in, same
    // checkpoint derivation, same persistence, same response shape.
    server_http_req plan_req{{{"id", id}}, {}, "/v1/video-pipelines/:id/plan", {}, plan.dump(), {}, should_stop};
    return post_video_pipeline_plan(plan_req);
}

// ── CLAIM FIRST, THEN CHECK -- and never the other way round ────────────────
//
// Every video route that allocates opens with this. The claim is taken BEFORE
// the training latch is read, so the interleaving that a check-then-claim
// allows -- training reads our latch while it is still clear, claims, and both
// sides proceed -- cannot happen: whichever side claims first is seen by the
// other's read. The training routes do the mirror image (claim theirs, then
// read ours), so a genuinely simultaneous pair BOTH refuse. Both refusing is
// safe; both proceeding is not.
//
// Returns a 503 to return immediately, or nullptr when the claim stands.
// `guard` must already hold its entry when this is called.
static server_http_res_ptr video_claim_then_check(const video_activity_guard &) {
    if (const std::string tjob = diffusion_train_active_job(); !tjob.empty()) {
        return video_training_busy(tjob);
    }
    return nullptr;
}

// ── WHAT MAY BE COPIED INTO THE LATCH ───────────────────────────────────────
//
// The activity string is PROCESS-WIDE state, and it is echoed back out by
// GET /v1/videos/status and by the training routes' 409. The model name that
// goes into it arrives from the request body, and on the generation routes it
// is never resolved against the registry first (a legacy alias is not looked up
// at all), so an unbounded, arbitrary caller-supplied string was being parked in
// shared state and reflected to other endpoints.
//
// Bounded and filtered here, once, for every site that names a model:
//
//   * cut to VIDEO_LATCH_NAME_MAX bytes, then back to a whole UTF-8 character
//     using the same validate_utf8() the rest of the server truncates with, so
//     a cut multi-byte sequence cannot reach the JSON writer;
//   * control characters and the quote used to delimit it are replaced, so the
//     string cannot break the quoted form it is embedded in or smuggle newlines
//     into a log line;
//   * empty (or entirely filtered away) yields no name at all rather than an
//     empty pair of quotes.
//
// Invalid UTF-8 that was ALREADY in the middle of the caller's string is not
// this function's job: `safe_json_to_str` serialises with
// `error_handler_t::replace`, which is the server-wide answer to that. What is
// this function's job is not to CREATE a new invalid sequence by cutting one in
// half, which is what the validate_utf8() step above prevents.
//
// This is a display label. It is deliberately NOT a validity check on the model
// name -- resolution does that, later and properly, and a name that fails it
// gets a 404 naming what the caller actually typed.
static constexpr size_t VIDEO_LATCH_NAME_MAX = 96;

static std::string video_latch_safe_name(const std::string & raw) {
    std::string out = raw.substr(0, VIDEO_LATCH_NAME_MAX);
    out.resize(validate_utf8(out));
    for (char & c : out) {
        const unsigned char u = (unsigned char) c;
        if (u < 0x20 || u == 0x7f || c == '\'' || c == '"' || c == '\\') { c = '?'; }
    }
    if (raw.size() > out.size()) { out += "..."; }
    return out;
}

// The phrase a refusal names, for a route that knows which model it is acting
// on. One spelling, so the latch and the message cannot drift.
static std::string video_latch_phrase(const std::string & what, const std::string & model) {
    const std::string safe = video_latch_safe_name(model);
    if (safe.empty()) { return what; }
    return what + " on '" + safe + "'";
}

// TEST HOOK. Holds a claim open for a fixed time so a test can observe the
// device as busy from another connection -- the in-flight window, which is the
// thing that cannot be observed from the steady state the other hooks create.
// Placed AFTER the claim and after the training check, so it stands in for the
// seconds a real load spends allocating.
static void video_test_stall_after_claim() {
    static const int ms = [] {
        const char * e = getenv("LLAMA_TEST_VIDEO_LOAD_STALL_MS");
        return e ? atoi(e) : 0;
    }();
    if (ms > 0) {
        LOG_WRN("%s: LLAMA_TEST_VIDEO_LOAD_STALL_MS -- holding the video device claim "
                "for %d ms\n", __func__, ms);
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    }
}

static int video_valid_up_to(const json & valid) {
    if (!valid.is_array() || valid.empty()) {
        return NO_FRAMES_FIT;
    }
    return valid.back().get<int>();
}

// P2-5, video half. `steps`, `cfg_scale` and `seed` were read out of the body
// with no range check at all on this path either. `steps` was ADJACENT to a
// crash before Phase 1 -- it multiplied the working pool -- and although Phase 3
// removed that dependence entirely, "the arena no longer cares" is not a reason
// to accept 9999 steps: it is a render that will run for days and a control that
// silently accepts a typo. Bounds enforced here, published on
// /v1/videos/status, and clamped by the form against the published values.
static constexpr int   MIN_STEPS     = 1;
static constexpr int   MAX_STEPS     = 150;
static constexpr float MIN_CFG_SCALE = 0.0f;
static constexpr float MAX_CFG_SCALE = 30.0f;
static const char * TEMP_DIR = "/tmp/";

// Enumerate the frame counts the LOADED model will actually accept.
//
// This exists so a UI never has to restate a model's frame rule. LTX-2.5 needs
// 1 plus a multiple of its VAE's temporal compression; AnimateDiff/SVD/CogVideo
// et al. take whatever they are handed. A client that hardcoded LTX-2.5's rule
// would be wrong for every other architecture, and a client that hardcoded a
// count would be wrong for LTX-2.5 -- which is exactly the 400 users were
// hitting from the web UI's fixed `frames = 16`.
//
// The list is produced BY ASKING THE VALIDATOR, one candidate at a time, rather
// than by reimplementing the rule here. That is deliberate: it makes the offered
// values and the rejected values the same function, so the two cannot drift.
// `check_frames_for_ctx` consults the loaded VAE's real temporal compression, so
// a conversion with a different compression is reflected here too.
//
// The enumeration does NOT replace the 400. A non-UI caller can still POST any
// number it likes and gets the same sentence it always did.
// The per-architecture request ceiling. See MAX_FRAMES_PER_REQUEST.
static int video_max_frames_for(enum llama_video_type type) {
    // The library owns this number; the server does not restate it.
    const int lib = llama_video_diffusion_max_frames(type);
    return lib > 0 ? lib : MAX_FRAMES_PER_REQUEST;
}

// Enumerate the loaded model's frame rule. THE CALLER MUST HOLD `vctx.mtx`:
// this reads `ctx` and asks the loaded VAE. It is called only from
// publish_snapshot, which runs inside load/swap/unload -- never on a request
// path, because a request that waited for this mutex would wait out the whole
// render (see the snapshot note in server-video.h).
// What the constraint is when no model is loaded: a live object saying "nothing
// enumerated", never an absent field. A client that got no `frames` at all could
// not tell "no model" from "old server".
static json video_frame_constraint_none() {
    return json {
        {"min",         MIN_FRAMES},
        {"max",         MAX_FRAMES_PER_REQUEST},
        {"valid",       json::array()},
        // Finding 20: no model, so nothing fits -- and the two fields say so
        // together. This used to read MIN_FRAMES.
        {"valid_up_to", NO_FRAMES_FIT},
        {"valid_at_steps", nullptr},
        {"recommended", nullptr},
        {"model_type",  nullptr},
    };
}

// The published snapshot, with the no-model default standing in before the first
// publish. Safe on any thread, at any time, including mid-render.
static json video_frames_snapshot(server_video_ctx & vctx) {
    const std::string raw = vctx.frames_json();
    if (raw.empty()) {
        return video_frame_constraint_none();
    }
    json out;
    try {
        out = json::parse(raw);
    } catch (const std::exception &) {
        return video_frame_constraint_none();
    }

    // ── TRIM TO WHAT THE DEVICE CAN DO *NOW* ────────────────────────────────
    //
    // The list above is a snapshot taken when the model was loaded. The
    // device-side admission check added for the Phase 3 review reads LIVE free
    // memory, and on a shared GPU that moves -- other models load and unload
    // around us. Observed during verification: the snapshot
    // published `valid_up_to: 66` and, minutes later, 66 frames was refused,
    // because another process had taken memory in between.
    //
    // A published ceiling that the very next request refuses is the Phase-1 F2
    // defect wearing new clothes: two fields of ours disagreeing about the same
    // question. So the enumeration is trimmed against the device at READ time,
    // which is the same moment the client will act on it.
    //
    // ONE device query, not one per candidate: the bound is monotone in frames,
    // so a downward scan over the already-enumerated list is enough. This runs
    // on a 1 Hz status poll and must stay cheap.
    //
    // It cannot be made exact -- free memory can change between this read and
    // the request that follows it -- and `device_limited` says so, rather than
    // presenting a moving quantity as a fixed one.
    if (vctx.ctx != nullptr && out.contains("valid") && out["valid"].is_array()) {
        struct llama_dit_ctx * dit = llama_video_diffusion_get_dit(vctx.ctx);
        if (dit != nullptr) {
            // THE PUBLISHED SNAPSHOT, not a fresh library call: this runs on the
            // status path, which deliberately never takes `video_ctx.mtx` so it
            // keeps answering mid-render (Phase 1 review F3). Asking the library
            // for the frame size here would need that lock, and without it the
            // call returns 0 and the trim silently does nothing -- which is what
            // it did on first attempt.
            const int w = vctx.width_snapshot.load();
            const int h = vctx.height_snapshot.load();
            if (w > 0 && h > 0) {
                json trimmed = json::array();
                bool limited = false;
                // ── THE AXIS THE COSTS ACTUALLY LIVE ON (review finding F2) ──
                //
                // This trimmed by PIXEL frame count against a DiT cost, and
                // both halves of that were wrong for a temporal VAE:
                //
                //  * the DiT does not see pixel frames. Under temporal
                //    compression 4 it denoises 1 + (N-1)/4 LATENT frames, so
                //    costing it at N over-reported its sequence length ~4x and
                //    trimmed counts the device renders comfortably.
                //
                //  * the clip DECODE, which is the larger allocation of the
                //    two, does not depend on the frame count AT ALL -- one
                //    chunk is live at a time, so its peak is set by W*H. No
                //    amount of trimming this list can bring it into budget,
                //    and nothing here was asking about it.
                //
                // Both are asked below on their own axis. `tc` is read from the
                // loaded VAE, which is fixed at load time and so is safe to
                // read on this deliberately lock-free status path.
                const int tc = llama_video_diffusion_temporal_compression_for_ctx(vctx.ctx);
                for (const auto & f : out["valid"]) {
                    const int n = f.get<int>();
                    const int latent_frames = tc > 1 ? 1 + (n - 1) / tc : n;
                    const int64_t tokens =
                        llama_dit_video_tokens(dit, w / 8, h / 8, latent_frames);
                    const size_t decode_need =
                        llama_video_diffusion_decode_graph_bytes(w, h, n, tc) +
                        llama_video_diffusion_decode_clip_bytes(
                            llama_video_diffusion_get_params(vctx.ctx).type, w, h, n, tc);
                    if (llama_dit_backend_can_fit(dit, tokens, nullptr, 0) &&
                        decode_need <= llama_video_diffusion_decode_budget_bytes()) {
                        trimmed.push_back(n);
                    } else {
                        limited = true;
                        break;  // monotone in frames: nothing above this fits either
                    }
                }
                out["valid"] = trimmed;
                // Finding 20: when the live trim empties the list, `valid_up_to`
                // must empty with it. It fell back to MIN_FRAMES here, so a
                // device that could render nothing published "up to 1 frame"
                // beside an empty `valid` -- and 1 was not in it.
                out["valid_up_to"] = video_valid_up_to(trimmed);
                // TRUE means this ceiling is bounded by DEVICE memory, which is
                // shared and moves -- not by anything fixed about the model.
                out["device_limited"] = limited;
                if (trimmed.empty()) {
                    // Finding 20, the third field. `recommended` survived the
                    // trim untouched, so a payload that had just said "no count
                    // fits" still recommended one -- and the form's
                    // `deriveFrameCount` reads `recommended` when `valid` is
                    // empty. Null is the only honest recommendation here.
                    out["recommended"] = nullptr;
                } else if (out.contains("recommended") && out["recommended"].is_number() &&
                           out["recommended"].get<int>() > trimmed.back().get<int>()) {
                    // Never default the UI to a count the device cannot render.
                    out["recommended"] = trimmed.back().get<int>();
                }
            }
        }
    }
    return out;
}

static json video_frame_constraint_locked(server_video_ctx & vctx) {
    json out = {
        {"min",        MIN_FRAMES},
        {"max",        MAX_FRAMES_PER_REQUEST},
        {"valid",      json::array()},
        {"valid_up_to", NO_FRAMES_FIT},
        {"valid_at_steps", nullptr},
        {"recommended", nullptr},
        {"model_type", nullptr},
    };

    if (vctx.ctx == nullptr || !llama_video_diffusion_is_ready(vctx.ctx)) {
        return out;
    }

    const enum llama_video_type type =
        llama_video_diffusion_get_params(vctx.ctx).type;

    const int max_frames = video_max_frames_for(type);
    out["max"] = max_frames;

    json valid = json::array();
    for (int f = MIN_FRAMES; f <= max_frames; f++) {
        if (llama_video_diffusion_check_frames_for_ctx(vctx.ctx, f, nullptr, 0)) {
            valid.push_back(f);
        }
    }

    out["valid"]      = valid;
    out["model_type"] = llama_video_type_name(type);

    // `valid_up_to` IS DERIVED FROM `valid`, NOT FROM THE ARCHITECTURE CEILING.
    //
    // Phase 1 review F2: this was set to `max_frames` BEFORE the enumeration and
    // never revised, so on Wan 2.1 the payload said `"valid":[1..61],
    // "valid_up_to":128` -- and the UI renders `valid_up_to` in its hint, so the
    // user was told 128 and met a 400 at 62. The whole point of enumerating is
    // that "valid" means valid; a second field contradicting the first is where
    // that promise leaked. The two now cannot disagree, because one is computed
    // from the other.
    //
    // `max` still reports the architecture's own ceiling, which is a different
    // question and remains honestly answered: it is what this model could ever
    // accept, where valid_up_to is what it will accept at this host's memory
    // budget and this model's default step count.
    out["valid_up_to"] = video_valid_up_to(valid);

    // WHICH STEP COUNT THIS LIST WAS COSTED AT -- AND SINCE PHASE 3 THAT NO
    // LONGER CHANGES THE ANSWER.
    //
    // Phase 3 review, 4.3. This field used to be load-bearing and its comment
    // said so: the working pool was linear in `steps`, so the list was only true
    // for one step count and a client that did not know which was treating a
    // conditional answer as absolute. Scoping the arena per step made the pool
    // step-INVARIANT (asserted in test-video-diffusion), so the enumeration is
    // now absolute and this field is a provenance note, not a caveat.
    //
    // Kept, and kept honest, rather than removed: an older client reads it, and
    // `valid_is_step_dependent` tells a newer one to stop qualifying the list.
    out["valid_at_steps"] =
        llama_video_diffusion_get_params(vctx.ctx).default_steps;
    out["valid_is_step_dependent"] = false;

    // The per-type recommendation is guaranteed valid under the type's DOCUMENTED
    // temporal compression. The loaded VAE is the authority, so if a conversion
    // ever carries a different one, the recommendation must move to a count that
    // is actually in the list -- otherwise the default the UI picks is itself a
    // 400. Snap up to the first valid count at or above it.
    const int recommended = llama_video_diffusion_get_recommended_frames(type);
    if (!valid.empty()) {
        int chosen = valid.back().get<int>();
        for (const auto & v : valid) {
            if (v.get<int>() >= recommended) { chosen = v.get<int>(); break; }
        }
        out["recommended"] = chosen;
    }
    return out;
}

//
// server_video_ctx implementation
//

void server_video_ctx::publish_snapshot() {
    // Caller holds `mtx`.
    const bool ready = ctx != nullptr && llama_video_diffusion_is_ready(ctx);
    const std::string frames = safe_json_to_str(video_frame_constraint_locked(*this));

    int w = 0, h = 0;
    if (ready) {
        llama_video_diffusion_frame_size(ctx, &w, &h);
    }

    ready_snapshot.store(ready);
    width_snapshot.store(w);
    height_snapshot.store(h);
    {
        std::lock_guard<std::mutex> lock(meta_mtx);
        model_path_snapshot  = ready ? model_path : std::string();
        lora_path_snapshot   = ready ? llama_video_diffusion_lora_path(ctx) : std::string();
        lora_scale_snapshot  = ready ? llama_video_diffusion_lora_scale(ctx) : 0.0f;
        frames_json_snapshot = frames;
    }
    // Lifecycle mirror: READY when generation-ready, otherwise UNLOADED --
    // except that a FAILED verdict stays until the next load attempt clears it
    // (the poller must see the terminal error, not a silent reset), and a
    // LOADING in progress is owned by the loader thread, not by this snapshot.
    const int lc = lifecycle.load();
    if (lc != VIDEO_LIFECYCLE_LOADING) {
        if (ready_snapshot.load()) {
            lifecycle.store(VIDEO_LIFECYCLE_READY);
        } else if (lc != VIDEO_LIFECYCLE_FAILED) {
            lifecycle.store(VIDEO_LIFECYCLE_UNLOADED);
        }
    }
}

const char * video_lifecycle_name(int state) {
    switch (state) {
        case VIDEO_LIFECYCLE_LOADING: return "loading";
        case VIDEO_LIFECYCLE_READY:   return "ready";
        case VIDEO_LIFECYCLE_FAILED:  return "failed";
        default:                      return "unloaded";
    }
}

server_video_ctx::~server_video_ctx() {
    // An in-flight async load owns `mtx` inside swap_model; join it before
    // tearing the context down under it.
    if (loader.joinable()) {
        loader.join();
    }
    unload();
}

bool server_video_ctx::load(const std::string & path, const std::string & lora_path, float lora_scale) {
    std::lock_guard<std::mutex> lock(mtx);

    if (ctx != nullptr) {
        llama_video_diffusion_free(ctx);
        ctx = nullptr;
    }

    ctx = llama_video_diffusion_load_with_lora(path.c_str(), lora_path.c_str(), lora_scale);
    if (ctx == nullptr) {
        model_path.clear();
        publish_snapshot();
        LOG_ERR("%s: failed to load video diffusion model from '%s'\n", __func__, path.c_str());
        return false;
    }

    model_path = path;
    publish_snapshot();
    LOG_INF("%s: loaded video diffusion model from '%s'\n", __func__, path.c_str());
    return true;
}

bool server_video_ctx::swap_model(const std::string & path, const std::string & lora_path, float lora_scale) {
    std::lock_guard<std::mutex> lock(mtx);

    // Check is_generating under lock to avoid TOCTOU race
    if (is_generating.load()) {
        LOG_ERR("%s: cannot swap model while generation is in progress\n", __func__);
        return false;
    }

    // Unload current model
    if (ctx != nullptr) {
        llama_video_diffusion_free(ctx);
        ctx = nullptr;
        model_path.clear();
        LOG_INF("%s: unloaded previous video diffusion model\n", __func__);
    }

    // Load new model. The adapter (or the explicit ABSENCE of one) is part of
    // the identity -- merged weights cannot be un-merged, so this reloads the
    // base file rather than leaving a previously merged adapter in place.
    ctx = llama_video_diffusion_load_with_lora(path.c_str(), lora_path.c_str(), lora_scale);
    if (ctx == nullptr) {
        model_path.clear();
        publish_snapshot();
        LOG_ERR("%s: failed to load video diffusion model from '%s'\n", __func__, path.c_str());
        return false;
    }

    model_path = path;
    publish_snapshot();
    LOG_INF("%s: swapped to video diffusion model '%s'\n", __func__, path.c_str());
    return true;
}

void server_video_ctx::unload() {
    std::lock_guard<std::mutex> lock(mtx);

    if (ctx != nullptr) {
        llama_video_diffusion_free(ctx);
        ctx = nullptr;
        model_path.clear();
        LOG_INF("%s: unloaded video diffusion model\n", __func__);
    }
    publish_snapshot();
}

//
// server_video_routes implementation
//

server_video_routes::~server_video_routes() {
    {
        std::lock_guard<std::mutex> lock(pipeline_workers_mtx);
        for (auto & worker : pipeline_workers) if (worker.joinable()) worker.join();
        pipeline_workers.clear();
    }
    common_prompt_enhancer_free(enhancer);
    enhancer = nullptr;
}

// Lazily load the prompt enhancer. Returns nullptr when none is configured or
// when loading failed -- both mean "generate from the raw prompt".
struct common_prompt_enhancer * server_video_routes::get_prompt_enhancer() {
    std::lock_guard<std::mutex> lock(enhancer_mtx);
    if (enhancer_tried) {
        return enhancer;
    }
    enhancer_tried = true;
    if (params.video_prompt_enhancer_model.empty()) {
        return nullptr;
    }
    common_prompt_enhancer_params pep;
    pep.model_path   = params.video_prompt_enhancer_model;
    pep.n_gpu_layers = params.video_prompt_enhancer_ngl;
    // THE BAND, AND THE CEILING THE MODEL IMPOSES ON IT. A configured band is
    // honoured up to what the loaded video model's text conditioning can carry
    // (LTX-2.5 resamples the caption into connector_max_sequence_length rows);
    // above that the extra words would be encoded and then dropped, so the
    // ceiling is applied here and said out loud rather than discovered as a
    // silently truncated caption.
    if (params.video_prompt_enhancer_min_words > 0 && params.video_prompt_enhancer_max_words > 0) {
        pep.min_words = params.video_prompt_enhancer_min_words;
        pep.max_words = params.video_prompt_enhancer_max_words;
    }
    const int rows = video_ctx.ctx
        ? llama_video_diffusion_text_conditioning_rows(video_ctx.ctx) : 0;
    if (rows > 0) {
        const int32_t ceiling = common_prompt_enhancer_max_words_for_rows(rows, /*headroom_percent=*/ 10);
        if (ceiling > 0 && pep.max_words > ceiling) {
            LOG_WRN("%s: the configured caption ceiling of %d words is past what this model's text "
                    "conditioning carries (%d rows, about %d words with 10%% headroom); using %d\n",
                    __func__, pep.max_words, rows, (int) ceiling, (int) ceiling);
            pep.max_words = ceiling;
            if (pep.min_words > pep.max_words) { pep.min_words = pep.max_words; }
        }
    }
    LOG_INF("%s: prompt enhancer caption band: %d-%d words\n", __func__, pep.min_words, pep.max_words);
    LOG_INF("%s: loading the LTX-2.5 prompt enhancer from '%s'\n", __func__, pep.model_path.c_str());
    enhancer = common_prompt_enhancer_init(pep);
    if (!enhancer) {
        LOG_WRN("%s: the prompt enhancer did not load; video generation will use raw prompts\n", __func__);
    }
    return enhancer;
}

server_video_routes::server_video_routes(const common_params & params)
    : params(params) {

    post_video_pipelines = [this](const server_http_req & req) -> server_http_res_ptr {
        json b = json::parse_no_throw(req.body);
        if (b.is_discarded() || !b.is_object()) return make_error("pipeline body must be an object", 400);
        std::string description = json_value(b, "description", std::string());
        if (description.empty()) return make_error("description is required", 400);
        std::string id = "vp-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        // "model" carries the image model the pipeline renders with (registry
        // filename). It is echoed so the UI can show it and checkpoint
        // generation can pass it through to /v1/images/generations.
        // video_model / video_lora pin the RENDER model+adapter pair, distinct
        // from "model" (the image model used for checkpoint generation). A
        // pipeline that renders with labeled references must pin an
        // adapter-carrying pair, or the implicit load serves a model that
        // refuses every reference.
        json p = {{"id", id}, {"revision", 1}, {"description", description}, {"status", "draft"}, {"model", json_value(b, "model", std::string())},
                  // chat_model pins the PLANNER, separate from the image and
                  // video models below: the storyboard can be revised with a
                  // different LLM than the one that drew the first plan.
                  {"chat_model", json_value(b, "chat_model", std::string())},
                  // image_lora names the in-context adapter the checkpoint model
                  // needs to take reference images. A pre-merged edit DiT needs
                  // none and leaves this empty.
                  {"image_lora", json_value(b, "image_lora", std::string())},
                  {"video_model", json_value(b, "video_model", std::string())}, {"video_lora", json_value(b, "video_lora", std::string())},
                  // Render-quality knobs, persisted from creation so they
                  // travel with the pipeline record. cfg_scale 0 keeps the
                  // single-branch (no-guidance) path; steps 0 keeps the model
                  // default; seed -1 lets the render worker use its own stable
                  // per-pipeline base. negative_prompt is applied to every
                  // segment on top of each shot's own.
                  {"cfg_scale", json_value(b, "cfg_scale", 0.0)}, {"steps", json_value(b, "steps", 0)},
                  {"seed", json_value(b, "seed", (long long) -1)}, {"negative_prompt", json_value(b, "negative_prompt", std::string())},
                  {"video_size", json_value(b, "video_size", std::string())},
                  {"duration_seconds", json_value(b, "duration_seconds", 10)}, {"fps", json_value(b, "fps", 24)},
                  {"shots", json::array()}, {"checkpoints", json::array()}, {"segments", json::array()}};
        // LABELED REFERENCE IMAGES: subjects the whole pipeline should keep
        // consistent. Each is persisted in the artifact store immediately, and
        // the pipeline record carries id/label/url only -- the bytes live in
        // one place, keyed by reference id.
        if (b.contains("references")) {
            if (!b["references"].is_array()) return make_error("'references' must be an array of {label, image_b64}", 400);
            json refs = json::array();
            int ri = 0;
            for (const auto & r : b["references"]) {
                if (!r.is_object() || !r.contains("image_b64") || !r["image_b64"].is_string() || r["image_b64"].get<std::string>().empty())
                    return make_error("each reference must carry a non-empty 'image_b64'", 400);
                const std::string label = r.value("label", "ref" + std::to_string(ri));
                std::string png;
                try { png = base64::decode(r["image_b64"].get<std::string>()); }
                catch (...) { return make_error("reference " + std::to_string(ri) + " is not valid base64", 400); }
                const std::string ref_id = id + "-ref-" + std::to_string(ri);
                if (!video_artifacts || !video_artifacts->save_png(ref_id, png))
                    return make_error("failed to persist reference image " + std::to_string(ri), 500);
                refs.push_back({{"id", ref_id}, {"label", label}, {"url", server_video_artifacts::checkpoint_url(ref_id, video_artifacts->png_version(ref_id))}});
                ri++;
            }
            p["references"] = refs;
        }
        std::lock_guard<std::mutex> lock(g_pipeline_mtx); g_video_pipelines[id] = p; db_video_pipeline_save(db, id, p);
        auto out = std::make_unique<server_http_res>(); out->status = 201; out->data = safe_json_to_str(p); out->headers["Cache-Control"] = "private, no-store"; return out;
    };
    get_video_pipeline = [this](const server_http_req & req) -> server_http_res_ptr {
        std::lock_guard<std::mutex> lock(g_pipeline_mtx); auto it = g_video_pipelines.find(req.get_param("id"));
        if (it == g_video_pipelines.end()) { json persisted = db_video_pipeline_get(db, req.get_param("id")); if (persisted.is_null()) return make_error("pipeline not found", 404); it = g_video_pipelines.emplace(req.get_param("id"), persisted).first; }
        // Successful renders supersede errors left by an earlier retry. Clear
        // this legacy field when hydrating a completed pipeline so old records
        // do not continue to look failed in the UI.
        if (json_value(it->second, "status", std::string()) == "complete" && it->second.contains("error")) {
            it->second.erase("error");
            db_video_pipeline_save(db, it->first, it->second);
        }
        // Re-stamp every checkpoint url with its CURRENT content hash. Records
        // written before the versioning fix (and every record whose still was
        // regenerated) otherwise carry a stale url that the browser's immutable
        // cache entry will satisfy forever.
        refresh_checkpoint_urls(it->second, video_artifacts);
        // The artifact urls this body carries are the version a client pins its
        // <img> src to, so the BODY must not be cached either: a stale copy
        // would hand back the previous version string and defeat the versioned
        // url entirely.
        auto out = std::make_unique<server_http_res>(); out->status = 200; out->data = safe_json_to_str(it->second); out->headers["Cache-Control"] = "private, no-store"; return out;
    };

    // Durable recent-pipeline index. The UI uses this on mount so a user can
    // leave the page or reload the browser without losing a review/render job.
    get_video_pipelines = [this](const server_http_req & req) -> server_http_res_ptr {
        int limit = 20;
        const std::string text_limit = req.get_param("limit");
        if (!text_limit.empty()) { try { limit = std::stoi(text_limit); } catch (...) {} }
        json data = json::array();
        for (auto & pipeline : db_video_pipelines_list(db, limit)) {
            const std::string id = json_value(pipeline, "id", std::string());
            if (!id.empty()) {
                std::lock_guard<std::mutex> lock(g_pipeline_mtx);
                if (json_value(pipeline, "status", std::string()) == "complete" && pipeline.contains("error")) {
                    pipeline.erase("error");
                    db_video_pipeline_save(db, id, pipeline);
                }
                // Refresh an already-hydrated entry too; otherwise the left
                // rail could retain a stale error field after a restart.
                g_video_pipelines[id] = pipeline;
                refresh_checkpoint_urls(g_video_pipelines[id], video_artifacts);
                // The response is built from this local copy, not from the map,
                // so it needs the same re-stamp or the list would hand back the
                // stale url while the cache entry held the fresh one.
                refresh_checkpoint_urls(pipeline, video_artifacts);
            }
            data.push_back(std::move(pipeline));
        }
        auto out = std::make_unique<server_http_res>(); out->status = 200;
        out->data = safe_json_to_str(json{{"object", "list"}, {"data", std::move(data)}});
        // Same reason as get_video_pipeline: this body names the artifact
        // versions, so a cached copy would pin clients to the old ones.
        out->headers["Cache-Control"] = "private, no-store";
        return out;
    };
    delete_video_pipeline = [this](const server_http_req & req) -> server_http_res_ptr {
        const std::string id = req.get_param("id");
        if (!server_video_artifacts::valid_id(id)) return make_error("invalid pipeline id", 400);
        json removed;
        {
            std::lock_guard<std::mutex> lock(g_pipeline_mtx);
            auto it = g_video_pipelines.find(id);
            if (it == g_video_pipelines.end()) {
                json persisted = db_video_pipeline_get(db, id);
                if (persisted.is_null()) return make_error("pipeline not found", 404);
                removed = std::move(persisted);
            } else {
                if (json_value(it->second, "status", std::string()) == "rendering")
                    return make_error("cancel the active render before deleting its pipeline", 409);
                removed = it->second;
                g_video_pipelines.erase(it);
            }
            g_pipeline_events.erase(id);
            g_pipeline_hydrated.erase(id);
        }
        // A pipeline owns its generated checkpoint PNGs, segment clips, full
        // clip and uploaded reference images. Remove every derived artifact
        // before deleting its database document; ids are generated server-side.
        std::set<std::string> artifact_ids;
        artifact_ids.insert(id);
        for (const auto & ref : json_value(removed, "references", json::array()))
            artifact_ids.insert(json_value(ref, "id", std::string()));
        for (const auto & cp : json_value(removed, "checkpoints", json::array()))
            artifact_ids.insert(json_value(cp, "artifact_id", std::string()));
        for (const auto & segment : json_value(removed, "segments", json::array()))
            artifact_ids.insert(json_value(segment, "artifact_id", json_value(segment, "id", std::string())));
        int files = 0;
        if (video_artifacts) for (const auto & artifact : artifact_ids)
            if (!artifact.empty() && video_artifacts->remove(artifact)) ++files;
        if (!db_video_pipeline_delete(db, id)) return make_error("failed to delete pipeline", 500);
        auto out = std::make_unique<server_http_res>(); out->status = 200;
        out->data = safe_json_to_str(json{{"id", id}, {"deleted", true}, {"artifacts_deleted", files}});
        return out;
    };

    post_video_pipeline_plan = [this](const server_http_req & req) -> server_http_res_ptr {
        std::lock_guard<std::mutex> lock(g_pipeline_mtx); auto it = g_video_pipelines.find(req.get_param("id"));
        if (it == g_video_pipelines.end()) return make_error("pipeline not found", 404);
        json b = json::parse_no_throw(req.body);
        if (b.is_discarded() || !b.is_object() || !b.contains("shots") || !b["shots"].is_array() || b["shots"].empty()) return make_error("plan requires a non-empty shots array", 400);
        it->second["shots"] = b["shots"]; it->second["revision"] = it->second.value("revision", 1) + 1; it->second["status"] = "planned";
        json cps = json::array(); int n = 0; int shot_index = 0;
        for (const auto & shot : b["shots"]) {
            if (!shot.is_object()) return make_error("each shot must be an object", 400);
            int count = json_value(shot, "checkpoint_count", 1);
            if (count < 1 || count > 16) return make_error("checkpoint_count must be 1..16", 400);
            const double start = json_value(shot, "start_seconds", 0.0);
            const double end = json_value(shot, "end_seconds", start);
            if (start < 0 || end < start) return make_error("shot times must be non-negative and ordered", 400);
            const double pipeline_duration = it->second.value("duration_seconds", 0.0);
            if (pipeline_duration > 0 && end > pipeline_duration + 0.01)
                return make_error("shot end time cannot exceed the pipeline duration", 400);
            const std::string prompt = json_value(shot, "prompt", it->second.value("description", std::string()));
            const std::string negative = json_value(shot, "negative_prompt", std::string());
            const json continuity = shot.contains("continuity") && shot["continuity"].is_object() ? shot["continuity"] : json::object();
            for (int k = 0; k < count; ++k) {
                const double t = count == 1 ? start : start + (end - start) * (double) k / (double) (count - 1);
                cps.push_back(json{{"id", req.get_param("id") + "-cp-" + std::to_string(n++)},
                                   {"shot_index", shot_index}, {"time_seconds", t},
                                   {"prompt", prompt}, {"negative_prompt", negative},
                                   {"continuity", continuity}, {"status", "pending"}, {"approval", "pending"}});
            }
            shot_index++;
        }
        it->second["checkpoints"] = cps; db_video_pipeline_save(db, it->first, it->second);
        // New checkpoints have no urls yet, but references do; re-stamp so the
        // body the UI applies carries versioned artifact urls only.
        refresh_checkpoint_urls(it->second, video_artifacts);
        auto out = std::make_unique<server_http_res>(); out->status = 200; out->data = safe_json_to_str(it->second); out->headers["Cache-Control"] = "private, no-store"; return out;
    };
    // ── SETTINGS: WHICH MODELS THIS PIPELINE RUNS ON ───────────────────────
    //
    // POST /v1/video-pipelines/:id/settings. A pipeline is a long-lived
    // document (it survives restarts and navigation), so the models it names
    // must be editable without recreating it: chat_model plans, model draws the
    // checkpoints, video_model/video_lora render the segments.
    //
    // THE RESET IS THE HONEST PART. Changing the checkpoint model after stills
    // exist invalidates them -- they were drawn by different weights -- so every
    // ready checkpoint is deleted and returned to `pending` rather than being
    // silently kept and stitched into a video the new model never saw. The
    // response reports how many were reset so the UI can say so.
    post_video_pipeline_settings = [this](const server_http_req & req) -> server_http_res_ptr {
        json b = json::parse_no_throw(req.body);
        if (b.is_discarded() || !b.is_object()) return make_error("settings body must be an object", 400);
        // String settings (model/adapter names, and the render-quality prompt
        // text) versus numeric settings (the render-quality knobs). They are
        // validated separately: forcing cfg_scale/steps/seed through the
        // string path below rejected every legitimate number.
        static const char * allowed_str[] = {"chat_model", "model", "image_lora", "video_model", "video_lora", "video_size", "negative_prompt"};
        static const char * allowed_num[] = {"cfg_scale", "steps", "seed"};
        for (const auto & item : b.items()) {
            bool known = false;
            for (const char * k : allowed_str) if (item.key() == k) { known = true; break; }
            for (const char * k : allowed_num) if (item.key() == k) { known = true; break; }
            if (!known) return make_error("Unknown setting '" + item.key() + "'. This endpoint sets chat_model, model, image_lora, video_model, video_lora, video_size, negative_prompt, cfg_scale, steps, seed.", 400);
        }
        std::lock_guard<std::mutex> lock(g_pipeline_mtx);
        const std::string id = req.get_param("id");
        auto it = g_video_pipelines.find(id);
        if (it == g_video_pipelines.end()) {
            json persisted = db_video_pipeline_get(db, id);
            if (persisted.is_null()) return make_error("pipeline not found", 404);
            it = g_video_pipelines.emplace(id, persisted).first;
        }
        const std::string status = it->second.value("status", std::string());
        if (status == "checkpointing" || status == "rendering")
            return make_error("pipeline is busy in " + status + "; change models when it is idle", 409);
        const std::string old_image_model = it->second.value("model", std::string());
        for (const char * key : allowed_str) {
            if (!b.contains(key)) continue;
            if (!b[key].is_string()) return make_error(std::string("'") + key + "' must be a string", 400);
            it->second[key] = b[key];
        }
        // Numeric quality knobs, each with the same bounds the video endpoint
        // enforces, so an out-of-range value is refused here with a clear
        // message rather than at render time. 0 (or absent) means "model
        // default": cfg_scale <= 1 keeps the single-branch path, steps 0 keeps
        // the model's own step count, seed < 0 means the pipeline's own base.
        if (b.contains("cfg_scale")) {
            if (!b["cfg_scale"].is_number()) return make_error("'cfg_scale' must be a number", 400);
            const double v = b["cfg_scale"].get<double>();
            if (v != 0.0 && (v < 1.0 || v > 20.0)) return make_error("'cfg_scale' must be 0 (model default) or between 1 and 20", 400);
            it->second["cfg_scale"] = v;
        }
        if (b.contains("steps")) {
            if (!b["steps"].is_number_integer()) return make_error("'steps' must be an integer", 400);
            const int v = b["steps"].get<int>();
            if (v != 0 && (v < 1 || v > 150)) return make_error("'steps' must be 0 (model default) or between 1 and 150", 400);
            it->second["steps"] = v;
        }
        if (b.contains("seed")) {
            if (!b["seed"].is_number_integer()) return make_error("'seed' must be an integer", 400);
            it->second["seed"] = b["seed"].get<long long>();
        }
        int reset = 0;
        const std::string new_image_model = it->second.value("model", std::string());
        if (new_image_model != old_image_model && it->second.contains("checkpoints")) {
            for (auto & cp : it->second["checkpoints"]) {
                const std::string artifact = json_value(cp, "artifact_id", std::string());
                if (!artifact.empty() && video_artifacts) video_artifacts->remove(artifact);
                if (json_value(cp, "status", std::string("pending")) != "pending") ++reset;
                cp["status"] = "pending";
                cp["approval"] = "pending";
                cp.erase("artifact_id");
                cp.erase("artifact_url");
            }
            if (reset > 0) it->second["status"] = "planned";
        }
        // A FUSED CHECKPOINT CANNOT CARRY A PINNED ADAPTER. Switching to a
        // pre-merged in-context file while an identity adapter is pinned leaves
        // a pipeline whose saved settings describe a double merge -- the exact
        // state that rendered noise. Clear the pin here, at the moment the
        // contradiction is created, so the record in the database and the file
        // it names agree. The render path also refuses the pair defensively.
        if (registry != nullptr && it->second.contains("image_lora") &&
            !json_value(it->second, "image_lora", std::string()).empty() &&
            !new_image_model.empty()) {
            diffusion_model_info info;
            if (registry->get_model(new_image_model, info) && info.premerged_in_context) {
                it->second["image_lora"] = std::string();
            }
        }
        db_video_pipeline_save(db, it->first, it->second);
        // The settings response re-stamps too: changing the model can reset
        // checkpoints, and the UI applies this body directly.
        refresh_checkpoint_urls(it->second, video_artifacts);
        auto out = std::make_unique<server_http_res>(); out->status = 200;
        out->data = safe_json_to_str(json{{"pipeline", it->second}, {"checkpoints_reset", reset}});
        out->headers["Cache-Control"] = "private, no-store";
        return out;
    };

    // CHAT-MODEL STORYBOARD: the chat handler plans, the pipeline validates.
    //
    // POST /v1/video-pipelines/:id/plan/generate seeds the conversation from
    // the description; POST /v1/video-pipelines/:id/plan/revise continues the
    // SAME stored conversation with a user instruction. Both funnel through
    // plan_pipeline_with_chat below, which is the only place that talks to the
    // chat model, validates its shots, and persists the transcript.
    //
    // The model's raw output is never trusted for timestamps or counts; the
    // validator re-derives every shot boundary and reuses the manual-plan
    // handler so a chat plan and a hand-written plan land in the same shape.
    post_video_pipeline_plan_generate = [this](const server_http_req & req) -> server_http_res_ptr {
        if (!chat_generator) return make_error("chat model is unavailable for planning", 503);
        json b = json::parse_no_throw(req.body);
        if (b.is_discarded() || !b.is_object()) return make_error("plan body must be an object", 400);
        const std::string id = req.get_param("id");
        json pipeline = pipeline_snapshot(id);
        if (pipeline.is_null()) return make_error("pipeline not found", 404);
        const std::string status = pipeline.value("status", std::string());
        if (status == "checkpointing" || status == "rendering") return make_error("pipeline is busy in " + status, 409);
        // A regenerate is a FRESH conversation, not a continuation: the user
        // asked for a new plan from the description, so the stored transcript is
        // replaced rather than appended to.
        json history = json::array();
        return plan_pipeline_with_chat(id, history, b, req.should_stop, /*replace_history=*/true);
    };
    post_video_pipeline_plan_revise = [this](const server_http_req & req) -> server_http_res_ptr {
        if (!chat_generator) return make_error("chat model is unavailable for planning", 503);
        json b = json::parse_no_throw(req.body);
        if (b.is_discarded() || !b.is_object()) return make_error("revise body must be an object", 400);
        const std::string message = json_value(b, "message", std::string());
        if (message.empty()) return make_error("'message' is required: describe the change you want", 400);
        const std::string id = req.get_param("id");
        json pipeline = pipeline_snapshot(id);
        if (pipeline.is_null()) return make_error("pipeline not found", 404);
        const std::string status = pipeline.value("status", std::string());
        if (status == "checkpointing" || status == "rendering") return make_error("pipeline is busy in " + status, 409);
        json history = pipeline.value("plan_messages", json::array());
        if (!history.is_array()) history = json::array();
        history.push_back({{"role", "user"}, {"content", message}});
        return plan_pipeline_with_chat(id, history, b, req.should_stop, /*replace_history=*/false);
    };
    post_video_pipeline_checkpoints = [this](const server_http_req & req) -> server_http_res_ptr {
        std::unique_lock<std::mutex> lock(g_pipeline_mtx); auto it = g_video_pipelines.find(req.get_param("id")); if (it == g_video_pipelines.end()) return make_error("pipeline not found", 404);
        if (!image_generator) return make_error("image generation is unavailable", 503);
        json options = json::parse_no_throw(req.body);
        if (options.is_discarded() || !options.is_object()) options = json::object();
        const std::string only_checkpoint_id = json_value(options, "checkpoint_id", std::string());
        json snapshot = it->second;
        std::vector<json> checkpoints;
        if (snapshot.contains("checkpoints") && snapshot["checkpoints"].is_array()) {
            for (const auto & cp : snapshot["checkpoints"]) {
                checkpoints.push_back(cp);
            }
        }
        std::vector<size_t> checkpoint_indexes;
        for (size_t i = 0; i < checkpoints.size(); ++i)
            if (only_checkpoint_id.empty() || json_value(checkpoints[i], "id", std::string()) == only_checkpoint_id)
                checkpoint_indexes.push_back(i);
        if (!only_checkpoint_id.empty() && checkpoint_indexes.empty()) return make_error("checkpoint not found", 404);
        if (checkpoint_indexes.empty()) return make_error("pipeline has no checkpoints", 409);
        // A new checkpoint invalidates only derived video output.  A targeted
        // retry leaves every other card and approval intact.
        for (size_t index : checkpoint_indexes) checkpoints[index]["approval"] = "pending";
        if (only_checkpoint_id.empty()) for (auto & cp : it->second["checkpoints"]) cp["approval"] = "pending";
        if (video_artifacts) {
            for (const auto & segment : it->second.value("segments", json::array()))
                video_artifacts->remove(json_value(segment, "artifact_id", json_value(segment, "id", std::string())));
            video_artifacts->remove(it->first);
        }
        it->second["segments"] = json::array(); it->second.erase("full_video");
        it->second["status"] = "checkpointing";
        it->second["progress"] = {{"stage", "checkpointing"}, {"completed", 0}, {"total", (int) checkpoint_indexes.size()}};
        db_video_pipeline_save(db, it->first, it->second);
        std::string pipeline_id = it->first;
        // Stage the pipeline's labeled reference images once: they go to every
        // checkpoint request, so each still frame sees the same subjects.
        json ref_payload = json::array();
        if (snapshot.contains("references") && snapshot["references"].is_array()) {
            for (const auto & r : snapshot["references"]) {
                std::string bytes;
                if (video_artifacts && video_artifacts->read_png(json_value(r, "id", std::string()), bytes))
                    ref_payload.push_back({{"label", r.value("label", "ref")}, {"image_b64", base64::encode(bytes)}});
            }
        }
        // Release the pipeline mutex before invoking diffusion: image generation
        // can take minutes and status/approval reads must remain responsive.
        lock.unlock();
        for (size_t work_index = 0; work_index < checkpoint_indexes.size(); ++work_index) {
            const size_t checkpoint_index = checkpoint_indexes[work_index];
            auto & cp = checkpoints[checkpoint_index];
            const std::string checkpoint_id = json_value(cp, "id", std::string());
            // Persist the currently-running card before entering the synchronous
            // image route. The route streams its true sampler steps through
            // /v1/images/status; pairing those steps with this id gives the UI
            // an honest per-checkpoint progress bar instead of a generic spinner.
            {
                std::lock_guard<std::mutex> progress_lock(g_pipeline_mtx);
                auto live = g_video_pipelines.find(pipeline_id);
                if (live != g_video_pipelines.end()) {
                    if (checkpoint_index < live->second["checkpoints"].size()) live->second["checkpoints"][checkpoint_index]["status"] = "generating";
                    live->second["progress"] = {{"stage", "checkpointing"}, {"completed", (int) work_index}, {"total", (int) checkpoint_indexes.size()}, {"active_checkpoint_id", checkpoint_id}, {"current_step", 0}, {"total_steps", 0}, {"fraction", 0.0}};
                    db_video_pipeline_save(db, pipeline_id, live->second);
                }
            }
            pipeline_push_event(db, pipeline_id, json({{"type", "checkpoint.started"}, {"checkpoint_id", checkpoint_id}, {"index", checkpoint_index}}));
            // A STILL IS ONE FRAME. A shot prompt written as beats ("Action:
            // 0-1s ...; 3-4s ...") asks an image model to draw four moments at
            // once, and it draws a collage or the wrong one. The still anchors
            // the shot's START (it rides as the cut's reference), so it is drawn
            // from everything before the "Action:" line.
            std::string still_prompt = cp.value("prompt", snapshot.value("description", ""));
            if (const size_t action_at = still_prompt.find("\nAction:"); action_at != std::string::npos) {
                const std::string beats = still_prompt.substr(action_at + 8);
                still_prompt = still_prompt.substr(0, action_at);
                // A LATER STILL DRAWS ITS OWN MOMENT. The middle and end stills
                // of a shot take the beat at their time ("2-3s: ..." for a still
                // 2 s in, the last beat for the end still) and say so, instead
                // of repeating the opening pose three times.
                const int si = json_value(cp, "shot_index", -1);
                const json shots = json_value(snapshot, "shots", json::array());
                const double shot_start = (si >= 0 && si < (int) shots.size()) ? json_value(shots[(size_t) si], "start_seconds", 0.0) : 0.0;
                const double offset = json_value(cp, "time_seconds", shot_start) - shot_start;
                if (offset > 0.01) {
                    const int want = std::max(0, std::min(3, (int) std::floor(offset - 1e-3)));
                    const std::string key = std::to_string(want) + "-" + std::to_string(want + 1) + "s:";
                    std::string beat;
                    if (const size_t at = beats.find(key); at != std::string::npos) {
                        const size_t from = at + key.size();
                        const size_t to = beats.find(';', from);
                        beat = beats.substr(from, to == std::string::npos ? std::string::npos : to - from);
                    }
                    if (!beat.empty()) {
                        // THE MOMENT LEADS; THE OPENING LINE IS COSTUME ONLY.
                        // Appending the beat after "Opening frame: ... ONE drawn
                        // katana held in both hands" drew the opening pose
                        // again: the middle and end stills of every shot of
                        // vp-1463123623779801 differed from the opening still
                        // by 2-10 mean pixel levels, and as keyframes they
                        // fought the action (three segments cut away through
                        // every audit retry). Rebuilt as Style + Camera + the
                        // moment + the opening line relabelled as who-wears-
                        // what, the jump shot's end still shows the jump.
                        std::string style_line, camera_line, opening_line;
                        std::istringstream lines(still_prompt);
                        for (std::string line; std::getline(lines, line);) {
                            if (line.rfind("Style:", 0) == 0) style_line = line;
                            else if (line.rfind("Camera:", 0) == 0) camera_line = line;
                            else if (line.rfind("Opening frame:", 0) == 0) opening_line = line.substr(14);
                        }
                        if (!style_line.empty() && !camera_line.empty() && !opening_line.empty()) {
                            still_prompt = style_line + "\n" + camera_line + "\nTHIS STILL:" + beat +
                                ". Draw exactly this moment: bodies, arms and swords in this pose.\n"
                                "Who is in the shot and what they wear (their pose at the START of the shot, which is NOT this still's pose):" +
                                opening_line;
                        } else {
                            still_prompt += "\nThis still shows the moment " + std::to_string(want) + "-" + std::to_string(want + 1) +
                                            " seconds into the shot, NOT the opening pose:" + beat + ".";
                        }
                    }
                }
            }
            json request = {{"prompt", still_prompt + continuity_suffix(json_value(cp, "continuity", json::object()))}, {"n", 1}, {"response_format", "b64_json"}};
            // THE VIDEO CANVAS DECIDES THE STILL'S SHAPE.
            //
            // Checkpoints used to come out at the image model's default
            // (square) while the video model renders its native 768x512
            // frame. LTX's image-to-video path bilinear-stretches the
            // conditioning frame to the render size with no aspect
            // correction, so keyed videos squashed the composition and
            // wobbled. Use the loaded video context's native frame first;
            // when the video model is unloaded (checkpointing holds the
            // image model), fall back to the pipeline's stored canvas, then
            // to LTX-2.5's native frame.
            //
            // A canvas the pipeline DECLARES wins over the loaded model's native
            // frame: the segments render at video_size, so a still drawn at the
            // model default (768x512 under a 1280x704 pipeline) is a different
            // shape from the film it anchors.
            {
                int canvas_w = 0, canvas_h = 0;
                {
                    const std::string stored = json_value(snapshot, "video_size", std::string());
                    int sw = 0, sh = 0;
                    if (!stored.empty() && parse_size(stored, sw, sh)) { canvas_w = sw; canvas_h = sh; }
                }
                if (canvas_w <= 0 || canvas_h <= 0) {
                    canvas_w = video_ctx.width_snapshot.load();
                    canvas_h = video_ctx.height_snapshot.load();
                }
                if (canvas_w <= 0 || canvas_h <= 0) { canvas_w = 768; canvas_h = 512; }
                if (canvas_w > 0 && canvas_h > 0)
                    request["size"] = std::to_string(canvas_w) + "x" + std::to_string(canvas_h);
            }
            // ── SCENE CHAIN: render from the previous checkpoint ────────────
            //
            // Character references fix WHO the subject is, but nothing fixed
            // WHAT SHE WORE or the visual style of the previous scene, so
            // consecutive checkpoints of one pipeline diverged wildly (black
            // bodysuit -> casual jacket, anime -> photoreal). The nearest
            // prior READY still is fed as an additional reference image and
            // named in the prompt, so each scene inherits its predecessor's
            // outfit, palette and rendering style while the caption moves the
            // scene forward. Checkpoint 0 (or a regeneration with no ready
            // predecessor) renders from the character references alone.
            std::string chain_png_b64;
            const size_t chain_from = checkpoint_prior_ready_index(checkpoints, checkpoint_index);
            if (chain_from < checkpoint_index) {
                const auto & prior = checkpoints[chain_from];
                std::string bytes;
                if (video_artifacts &&
                    video_artifacts->read_png(json_value(prior, "artifact_id", std::string()), bytes) &&
                    !bytes.empty())
                    chain_png_b64 = base64::encode(bytes);
            }
            // A CUT DOES NOT INHERIT ITS NEIGHBOUR'S COMPOSITION. The anchor
            // instruction below makes the model keep the previous still almost
            // wholesale, so a storyboard of cuts came back as near-identical
            // pairs, and a solo close-up after a two-shot drew the second
            // character twice (vp-1398958485561730, 2026-09-29). When named
            // character references already pin who the subjects are and what
            // they wear, a shot that opens on a cut renders from those alone.
            {
                const int si = json_value(cp, "shot_index", -1);
                const json shots = json_value(snapshot, "shots", json::array());
                // Chaining WITHIN one shot is kept: its middle and end stills
                // should continue its opening still, not start over.
                const bool same_shot = chain_from < checkpoint_index &&
                    json_value(checkpoints[chain_from], "shot_index", -2) == si;
                if (!chain_png_b64.empty() && !ref_payload.empty() && si > 0 && si < (int) shots.size() && !same_shot &&
                    json_value(shots[(size_t) si], "transition", std::string()) == "cut")
                    chain_png_b64.clear();
            }
            // Diffusion models are addressed by their installed filename; pass
            // the pipeline's model through when one was named at creation, and
            // fall back to the deployment's configured default image model.
            // Without a fallback every checkpoint 503s on a server whose
            // image context is empty, which is the normal state after restart.
            if (snapshot.contains("model") && snapshot["model"].is_string() && !snapshot["model"].get<std::string>().empty()) {
                std::string image_model = snapshot["model"].get<std::string>();
                if (image_model.rfind(".gguf") != image_model.size() - 5) image_model += ".gguf";
                request["model"] = image_model;
            } else if (const char * default_image = std::getenv("LLAMA_IMAGE_MODEL"); default_image && *default_image) {
                request["model"] = default_image;
            }
            if (!ref_payload.empty()) {
                std::string labels;
                for (const auto & ref : ref_payload) {
                    const std::string label = json_value(ref, "label", std::string());
                    if (!label.empty()) labels += (labels.empty() ? "" : ", ") + label;
                }
                // Image conditioners accept pixels rather than label tensors. Put
                // each assigned label in the text instruction too, so the labels
                // remain meaningful to the checkpoint model instead of being
                // discarded at the request boundary.
                if (!labels.empty()) request["prompt"] = json_value(request, "prompt", std::string()) + "\nReference subjects to preserve: " + labels + ".";
            }
            // Name the chain anchor for the model: without an instruction the
            // extra reference is just a second plate the adapter may ignore or
            // paste. With it, the caption tells the adapter the anchor is the
            // CONTINUITY source (outfit, style) while the scene itself comes
            // from the text. Krea-2 in-context takes up to 4 references; one
            // character plate plus one anchor leaves headroom.
            // Within one shot the anchor is the shot's EARLIER still, and "keep
            // it exactly" made the start, middle and end stills of every shot
            // near-identical copies of the opening pose (vp-1443523220987316),
            // which as keyframes would freeze the action. A same-shot anchor
            // keeps characters, camera and setting and redraws the poses.
            if (!chain_png_b64.empty()) {
                const bool anchor_same_shot = chain_from < checkpoint_index &&
                    json_value(checkpoints[chain_from], "shot_index", -2) == json_value(cp, "shot_index", -1);
                request["prompt"] = json_value(request, "prompt", std::string()) + (anchor_same_shot
                    ? "\nThe final reference image is an EARLIER moment of this same shot: keep the same characters, outfits, art style, palette, camera angle and background, "
                      "but redraw the characters' bodies, arms and swords in the NEW pose this moment describes. Do not copy the earlier pose. Each character appears exactly once."
                    : "\nThe final reference image is the immediately preceding scene: keep the same character, outfit, art style and colour palette exactly, and change only what this scene's action and setting require.");
            }
            // ── WHICH ROUTE TAKES REFERENCES ────────────────────────────────
            //
            // /v1/images/generations ACCEPTS a `references` key and has no
            // reference path at all: it is a text-to-image route, so the
            // references were silently dropped and every checkpoint still came
            // back drawn from the prompt alone (2026-09-24: a 9-checkpoint
            // Yoruichi pipeline whose stills did not resemble the reference at
            // all). References only mean anything to /v1/images/edits, which
            // conditions the model on the pixels. Route there whenever the
            // pipeline has references, and let a refusal FAIL the pipeline
            // loudly -- a reference-bearing pipeline must not quietly render
            // unconditioned stills and call the job done.
            std::string image_route = "/v1/images/generations";
            // The chain anchor routes through the edits endpoint too: it is a
            // reference image like any other, and it exists only when there are
            // pixels to condition on.
            if (!ref_payload.empty() || !chain_png_b64.empty()) {
                image_route = "/v1/images/edits";
                json images = json::array();
                for (const auto & ref : ref_payload) images.push_back(json_value(ref, "image_b64", std::string()));
                if (!chain_png_b64.empty()) images.push_back(chain_png_b64);
                request["images"] = images;
                // The in-context adapter is what gives a Krea-2 DiT a reference
                // path. A pipeline may pin one; when it does not, the model
                // itself must already be reference-capable or the edits route
                // refuses -- and that refusal is the right answer, not a
                // silently unconditioned render.
                std::string image_lora = json_value(snapshot, "image_lora", std::string());
                // The default Krea-2 image model may be a Turbo checkpoint. Its base
                // DiT is text-to-image only; the identity adapter is the actual
                // reference path. Make that pairing automatic for a pipeline
                // with references, while leaving other edit-capable models
                // (Qwen/Flux) free to run without a Krea adapter. An explicit
                // pipeline pin always wins.
                const std::string requested_image_model = json_value(request, "model", std::string());
                // A fused checkpoint already carries the in-context weights.
                // Merging the separate adapter on top reloads ~15 GB, doubles
                // the identity merge, and makes the result drift under the
                // prompt. Registry metadata says whether the FILE is fused, so
                // the pipeline can skip the adapter before loading anything.
                bool image_model_premerged = false;
                bool image_model_known     = false;
                bool image_model_is_krea2  = false;
                if (registry != nullptr && !requested_image_model.empty()) {
                    diffusion_model_info image_info;
                    if (registry->get_model(requested_image_model, image_info)) {
                        image_model_known     = true;
                        image_model_premerged = image_info.premerged_in_context;
                        // The edits endpoint's Krea-2 path blurs reference
                        // scenes by default (isolate_subject): the in-context
                        // adapter otherwise pastes the reference's own scene
                        // into the render as a half-copied plate (2026-09-25
                        // split-background diagnosis). Send the flag explicitly
                        // so a pipeline render is pinned by the pipeline, not
                        // by endpoint defaults. The registry architecture
                        // classifier says "krea2" for these files, so this does
                        // not depend on the loader enum's numbering.
                        image_model_is_krea2  = (image_info.architecture == "krea2");
                    }
                }
                // EXPLICIT PIN AND FUSED FILE CONTRADICT EACH OTHER, and the
                // file wins. The adapter is the reference path, but this
                // checkpoint already HAS that path in its own weights, so a
                // pinned adapter here would apply the identity transform twice.
                // That was the 2026-09-24 failure with the auto-adapter; a pin
                // would reproduce it by hand. Drop the pin, keep the render
                // reference-conditioned, and say so rather than render noise.
                // A pipeline that pins the adapter on a genuinely plain Krea
                // checkpoint is untouched by this branch.
                if (image_model_premerged && !image_lora.empty()) {
                    SRV_WRN("video pipeline %s: checkpoint '%s' is PRE-MERGED in-context; "
                            "ignoring the pinned adapter '%s' so the identity transform is "
                            "not applied twice\n",
                            pipeline_id.c_str(), requested_image_model.c_str(), image_lora.c_str());
                    image_lora.clear();
                }
                // One decision point, one rule: the fused checkpoint's own GGUF
                // metadata says whether the adapter is needed, not the filename.
                if (image_lora.empty())
                    image_lora = krea2_auto_identity_lora(requested_image_model,
                                                          image_model_known,
                                                          image_model_premerged,
                                                          /*request_has_references=*/true);
                if (!image_lora.empty())
                    request["lora"] = json{{"name", image_lora}, {"scale", 1.0}};
                if (image_model_is_krea2) {
                    request["isolate_subject"] = true;
                    if (!ref_payload.empty()) {
                        json isolate_indices = json::array();
                        for (size_t i = 0; i < ref_payload.size(); i++) isolate_indices.push_back((int) i);
                        request["isolate_subject_indices"] = isolate_indices;
                    }
                }
            }
            server_http_req image_req{{}, {}, image_route, {}, request.dump(), {}, req.should_stop};
            // ROUTE ON WHAT THE REQUEST ACTUALLY IS, not on ref_payload alone.
            // image_route (and whether request["images"] was populated) is
            // decided above by "has references OR a chain anchor" -- a
            // checkpoint with no persistent references but a prior-shot chain
            // image still builds an edits-shaped body. Dispatching on
            // ref_payload alone sent that body to image_generator, which
            // rejects the unrecognized "images" key with a 400: every
            // checkpoint after the first failed as soon as the chain feature
            // shipped, for every pipeline with no persistent references
            // (2026-09-26, vp-1195234524239137 cp-1).
            const bool is_edit_request = image_route == "/v1/images/edits";
            auto image_res = (is_edit_request && image_editor)
                ? image_editor(image_req)
                : image_generator(image_req);
            drain_stream_body(image_res);
            auto fail_pipeline = [&](const std::string & message, int status) -> server_http_res_ptr {
                std::lock_guard<std::mutex> fail_lock(g_pipeline_mtx);
                auto fail = g_video_pipelines.find(pipeline_id);
                if (fail != g_video_pipelines.end()) { fail->second["status"] = "failed"; fail->second["error"] = message; db_video_pipeline_save(db, pipeline_id, fail->second); }
                return make_error(message, status);
            };
            if (!image_res || image_res->status < 200 || image_res->status >= 300) {
                SRV_WRN("video pipeline %s: checkpoint image request failed with status %s: %s\n", pipeline_id.c_str(), image_res ? std::to_string(image_res->status).c_str() : "no-response", image_res ? image_res->data.substr(0, 300).c_str() : "");
                return fail_pipeline("checkpoint image generation failed", 502);
            }
            json image_doc = json::parse_no_throw(image_res->data);
            std::string png_b64;
            if (!image_doc.is_discarded() && image_doc.contains("data") && image_doc["data"].is_array() && !image_doc["data"].empty()) png_b64 = json_value(image_doc["data"][0], "b64_json", std::string());
            if (png_b64.empty()) return fail_pipeline("checkpoint response did not contain an image", 502);
            std::string png; try { png = base64::decode(png_b64); } catch (...) { return fail_pipeline("checkpoint image was not valid base64", 502); }
            const std::string artifact_id = cp["id"].get<std::string>() + "-image";
            if (!video_artifacts || !video_artifacts->save_png(artifact_id, png)) return fail_pipeline("failed to persist checkpoint image", 500);
            // The URL carries a content hash: "Regenerate" rewrites this same
            // artifact id, and a byte-identical URL would leave the browser
            // showing the previous render under its immutable cache entry.
            cp["status"] = "ready"; cp["artifact_id"] = artifact_id; cp["artifact_url"] = server_video_artifacts::checkpoint_url(artifact_id, video_artifacts ? video_artifacts->png_version(artifact_id) : std::string()); cp.erase("image_response");
            // Keep reference provenance beside the still.  This is not merely
            // display metadata: downstream review, invalidation and rendering
            // need to know exactly which persisted subject pixels conditioned
            // this checkpoint.  Previously the worker sent the pixels but
            // dropped their labels here, leaving every completed card to claim
            // no association and making reference fidelity impossible to audit.
            json reference_labels = json::array();
            for (const auto & ref : ref_payload) {
                const std::string label = json_value(ref, "label", std::string());
                if (!label.empty()) reference_labels.push_back(label);
            }
            cp["reference_labels"] = std::move(reference_labels);
            cp["reference_count"] = static_cast<int>(ref_payload.size());
            // Publish each completed still immediately. Waiting for the whole
            // batch made finished cards keep a misleading "generating" state
            // while the next checkpoint was denoising.
            {
                std::lock_guard<std::mutex> progress_lock(g_pipeline_mtx);
                auto live = g_video_pipelines.find(pipeline_id);
                if (live != g_video_pipelines.end() && checkpoint_index < live->second["checkpoints"].size()) {
                    live->second["checkpoints"][checkpoint_index] = cp;
                    live->second["progress"] = {{"stage", "checkpointing"}, {"completed", (int) work_index + 1}, {"total", (int) checkpoint_indexes.size()}};
                    db_video_pipeline_save(db, pipeline_id, live->second);
                }
            }
            pipeline_push_event(db, pipeline_id, json({{"type", "checkpoint.completed"}, {"checkpoint_id", checkpoint_id}, {"index", checkpoint_index}}));
        }
        std::lock_guard<std::mutex> finish_lock(g_pipeline_mtx); auto finish = g_video_pipelines.find(pipeline_id); if (finish == g_video_pipelines.end()) return make_error("pipeline not found", 404);
        finish->second["checkpoints"] = checkpoints; finish->second["status"] = "awaiting_approval";
        finish->second["progress"] = {{"stage", "awaiting_approval"}, {"completed", (int) checkpoint_indexes.size()}, {"total", (int) checkpoint_indexes.size()}};
        // A retry after one failed checkpoint pass can complete successfully.
        // Do not leave the old error attached to an awaiting-approval pipeline:
        // it made a successful set of reference-conditioned stills look failed
        // in the UI and in every later API snapshot.
        finish->second.erase("error");
        db_video_pipeline_save(db, pipeline_id, finish->second);
        // The UI applies this response body directly as the pipeline state, so
        // the artifact urls must carry the CURRENT content hashes -- a body
        // without them would put a stale, immutable-cached url back into the
        // <img> right after the still was regenerated.
        refresh_checkpoint_urls(finish->second, video_artifacts);
        auto out = std::make_unique<server_http_res>(); out->status = 202; out->data = safe_json_to_str(finish->second); out->headers["Cache-Control"] = "private, no-store"; return out;
    };
    post_video_pipeline_checkpoint_regenerate = [this](const server_http_req & req) -> server_http_res_ptr {
        json body = {{"checkpoint_id", req.get_param("checkpoint_id")}};
        server_http_req regenerate_req{req.params, req.headers, req.path, req.query_string, body.dump(), {}, req.should_stop};
        return post_video_pipeline_checkpoints(regenerate_req);
    };
    delete_video_pipeline_checkpoint = [this](const server_http_req & req) -> server_http_res_ptr {
        std::lock_guard<std::mutex> lock(g_pipeline_mtx);
        auto it = g_video_pipelines.find(req.get_param("id"));
        if (it == g_video_pipelines.end()) return make_error("pipeline not found", 404);
        const std::string status = it->second.value("status", std::string());
        if (status == "checkpointing" || status == "rendering") return make_error("pipeline is busy", 409);
        const std::string checkpoint_id = req.get_param("checkpoint_id");
        bool found = false;
        for (auto & cp : it->second["checkpoints"]) {
            if (json_value(cp, "id", std::string()) != checkpoint_id) continue;
            found = true;
            if (video_artifacts) video_artifacts->remove(json_value(cp, "artifact_id", std::string()));
            cp["status"] = "pending"; cp["approval"] = "pending";
            cp.erase("artifact_id"); cp.erase("artifact_url"); cp.erase("reference_labels"); cp.erase("reference_count");
        }
        if (!found) return make_error("checkpoint not found", 404);
        // Clips were derived from the removed frame, so discard them while
        // retaining the storyboard and all other checkpoint cards.
        if (video_artifacts) {
            for (const auto & segment : it->second.value("segments", json::array()))
                video_artifacts->remove(json_value(segment, "artifact_id", json_value(segment, "id", std::string())));
            video_artifacts->remove(it->first);
        }
        it->second["segments"] = json::array();
        it->second.erase("full_video"); it->second.erase("workflow_id");
        it->second["status"] = "planned";
        it->second["progress"] = {{"stage", "planned"}, {"completed", 0}, {"total", (int) it->second["checkpoints"].size()}};
        db_video_pipeline_save(db, it->first, it->second);
        // The survivors' urls must be re-stamped: this handler erased one
        // checkpoint's url above, and every body the UI applies directly must
        // carry versioned (immutable-honest) urls or none at all.
        refresh_checkpoint_urls(it->second, video_artifacts);
        auto out = std::make_unique<server_http_res>(); out->status = 200; out->data = safe_json_to_str(it->second); out->headers["Cache-Control"] = "private, no-store"; return out;
    };
    delete_video_pipeline_checkpoints = [this](const server_http_req & req) -> server_http_res_ptr {
        std::lock_guard<std::mutex> lock(g_pipeline_mtx);
        auto it = g_video_pipelines.find(req.get_param("id"));
        if (it == g_video_pipelines.end()) return make_error("pipeline not found", 404);
        const std::string status = it->second.value("status", std::string());
        if (status == "checkpointing" || status == "rendering") return make_error("pipeline is busy", 409);
        if (video_artifacts) {
            for (const auto & cp : it->second.value("checkpoints", json::array())) video_artifacts->remove(json_value(cp, "artifact_id", std::string()));
            for (const auto & segment : it->second.value("segments", json::array()))
                video_artifacts->remove(json_value(segment, "artifact_id", json_value(segment, "id", std::string())));
            video_artifacts->remove(it->first);
        }
        for (auto & cp : it->second["checkpoints"]) {
            cp["status"] = "pending"; cp["approval"] = "pending";
            cp.erase("artifact_id"); cp.erase("artifact_url"); cp.erase("reference_labels"); cp.erase("reference_count");
        }
        it->second["segments"] = json::array();
        it->second.erase("full_video"); it->second.erase("workflow_id");
        it->second["status"] = "planned"; it->second["progress"] = {{"stage", "planned"}, {"completed", 0}, {"total", 0}};
        db_video_pipeline_save(db, it->first, it->second);
        auto out = std::make_unique<server_http_res>(); out->status = 200; out->data = safe_json_to_str(it->second); return out;
    };
    post_video_pipeline_checkpoint_approve = [this](const server_http_req & req) -> server_http_res_ptr {
        std::lock_guard<std::mutex> lock(g_pipeline_mtx); auto it = g_video_pipelines.find(req.get_param("id"));
        if (it == g_video_pipelines.end()) return make_error("pipeline not found", 404);
        bool found = false; for (auto & cp : it->second["checkpoints"]) if (cp.value("id", "") == req.get_param("checkpoint_id")) { cp["approval"] = "approved"; found = true; }
        if (!found) return make_error("checkpoint not found", 404);
        db_video_pipeline_save(db, it->first, it->second);
        // The UI applies this body directly; keep it uncached so the versioned
        // artifact urls it carries are always the ones the browser acts on.
        auto out = std::make_unique<server_http_res>(); out->status = 200; out->data = safe_json_to_str(it->second); out->headers["Cache-Control"] = "private, no-store"; return out;
    };
    post_video_pipeline_render = [this](const server_http_req & req) -> server_http_res_ptr {
        std::unique_lock<std::mutex> lock(g_pipeline_mtx); auto it = g_video_pipelines.find(req.get_param("id")); if (it == g_video_pipelines.end()) return make_error("pipeline not found", 404);
        for (const auto & cp : it->second["checkpoints"]) if (json_value(cp, "approval", std::string("pending")) != "approved") return make_error("all checkpoints must be approved before rendering", 409);
        if (!video_generator) return make_error("video generation is unavailable", 503);
        json render_options = json::parse_no_throw(req.body);
        if (render_options.is_discarded() || !render_options.is_object()) render_options = json::object();
        json snapshot = it->second; const std::string pipeline_id = it->first;
        std::string semanta_error; const std::string external_workflow = semanta_submit_workflow(snapshot, semanta_error);
        if (const char * configured = std::getenv("LLAMA_SEMANTA_WORKFLOW_URL"); configured && *configured && external_workflow.empty()) return make_error(semanta_error, 502);
        const std::string workflow_id = external_workflow.empty() ? "semanta-local-" + pipeline_id : external_workflow;
        it->second["status"] = "rendering"; it->second.erase("error"); it->second["workflow_id"] = workflow_id; it->second["workflow_backend"] = external_workflow.empty() ? "local" : "semanta"; it->second["progress"] = {{"stage", "rendering"}, {"completed", 0}, {"total", (int)snapshot["shots"].size()}}; db_video_pipeline_save(db, pipeline_id, it->second);
        if (!external_workflow.empty()) { auto out = std::make_unique<server_http_res>(); out->status = 202; out->data = safe_json_to_str(it->second); out->headers["Cache-Control"] = "private, no-store"; lock.unlock(); return out; }
        lock.unlock();
        // push_event locks g_pipeline_mtx itself; the handler must NOT hold
        // that mutex here or the render request deadlocks on its own lock and
        // every other pipeline endpoint wedges behind it.
        pipeline_push_event(db, pipeline_id, json({{"type","workflow.started"},{"pipeline_id",pipeline_id},{"workflow_id",workflow_id}}));
        const std::string id_copy = pipeline_id;
        std::thread worker([this, snapshot, id_copy, render_options]() mutable {
        // ── THE RENDER OWNS THE DEVICE FOR ITS WHOLE RUN ────────────────────
        //
        // A pipeline render issues one /v1/videos/generations per segment --
        // 32 of them for a 10-second, 3-shot storyboard. Each call evicts peers
        // at ITS OWN start, but between calls the flag went clear, so a chat or
        // image request landing in the gap re-spawned a model onto the GPU and
        // segment N+1's DiT allocation then hit cudaMalloc OOM (2026-09-26,
        // vp-1195234524239137 segment 11: chat model Qwen3.8-27B reloaded
        // mid-render, 1920 MiB refused, whole render failed). Holding one
        // activity claim across the ENTIRE segment loop keeps
        // video_generation_active() true the whole time, so the model router
        // and image loader defer their spawns until the render finishes rather
        // than racing it for VRAM. The guard releases on every exit path,
        // including the exception path below.
        video_activity_guard pipeline_device{ "a video pipeline render" };
        // Wrap the whole worker: an unhandled exception here (nlohmann
        // type_error.306 on a null JSON node, DB hiccups, anything) kills the
        // process at join instead of failing the pipeline. Fail the PIPELINE.
        try {
        json segments = json::array(); int index = 0;
        // Whether the LAST rendered segment actually produced a clip. A shot
        // whose render failed, or whose response carried no mp4, must NOT be
        // chained from: 'continue' would graft the next shot onto a tail that
        // does not exist (or worse, onto the previous successful segment,
        // skipping a shot entirely).
        bool previous_segment_ok = false;
        std::string last_retained_gen_id;
        // Long LTX trajectories drift in identity, wardrobe and skin tone. A
        // 30-second request receives the MSR reference only at conditioning
        // time; it has no later identity anchor, so it can look right for the
        // opening frames and become a different person before the end. Split a
        // long storyboard shot into short, independently grounded render
        // segments. Each segment restarts from the approved checkpoint plus
        // the user's MSR reference slots, then the persisted artifacts are
        // concatenated into the requested long video. Four seconds is below
        // the observed drift window while retaining useful motion per clip.
        constexpr double IDENTITY_ANCHORED_SEGMENT_SECONDS = 4.0;
        json shots_snapshot = json::array();
        const json source_shots = json_value(snapshot, "shots", json::array());
        for (size_t source_index = 0; source_index < source_shots.size(); ++source_index) {
            const auto & source = source_shots[source_index];
            if (!source.is_object()) continue;
            const double start = json_value(source, "start_seconds", 0.0);
            const double end = json_value(source, "end_seconds", start);
            if (end <= start) continue;
            for (double part_start = start; part_start < end - 1e-6;) {
                const double part_end = std::min(end, part_start + IDENTITY_ANCHORED_SEGMENT_SECONDS);
                json part = source;
                part["start_seconds"] = part_start;
                part["end_seconds"] = part_end;
                part["_source_shot_index"] = static_cast<int>(source_index);
                // Only a shot's FIRST part can open on a cut; its later parts
                // are the same shot and always continue.
                part["_opens_shot"] = part_start == start;
                shots_snapshot.push_back(std::move(part));
                part_start = part_end;
            }
        }
        // CHECKPOINTS ARE CONTINUITY, NOT CUT POINTS. Each source shot's first
        // approved checkpoint anchors all of its short identity-preserving
        // segments; other checkpoints remain scene guidance.
        // The segment loop is a RANGE so the vision audit below can re-render
        // a failed segment (as a cut, new seed) and the continuations that
        // hang off it, in place.
        std::vector<bool> force_cut(shots_snapshot.size(), false);
        std::vector<long long> seed_bump(shots_snapshot.size(), 0);
        auto render_range = [&](size_t from, size_t to) -> bool {
        index = (int) from;
        previous_segment_ok = from > 0;
        for (size_t si = from; si < to && si < shots_snapshot.size(); ++si) {
            const auto & shot = shots_snapshot[si];
            if (!shot.is_object()) continue;
            const int source_shot_index = json_value(shot, "_source_shot_index", index);
            const double shot_start = json_value(shot, "start_seconds", 0.0);
            const double shot_end = json_value(shot, "end_seconds", shot_start);
            json shot_checkpoints = json::array();
            for (const auto & cp : snapshot["checkpoints"]) {
                if (json_value(cp, "shot_index", -1) == source_shot_index)
                    shot_checkpoints.push_back(cp);
            }
            if (shot_checkpoints.empty()) {
                std::lock_guard<std::mutex> l(g_pipeline_mtx);
                auto cur = g_video_pipelines.find(id_copy);
                if (cur != g_video_pipelines.end()) {
                    cur->second["status"] = "failed";
                    cur->second["error"] = "shot has no approved checkpoints";
                    db_video_pipeline_save(db, id_copy, cur->second);
                }
                return false;
            }
            const json & cp = shot_checkpoints[0];
            { std::lock_guard<std::mutex> l(g_pipeline_mtx); auto cur=g_video_pipelines.find(id_copy); if(cur==g_video_pipelines.end() || json_value(cur->second, "status", std::string())=="cancelled") return false; cur->second["progress"]={{"stage","rendering"},{"completed",index},{"total",(int)shots_snapshot.size()}}; db_video_pipeline_save(db,id_copy,cur->second); }
            pipeline_push_event(db, id_copy, json({{"type","segment.started"},{"index",index}}));
            std::string image;
            const std::string checkpoint_artifact = json_value(cp, "artifact_id", std::string());
            std::string checkpoint_png;
            if (!checkpoint_artifact.empty() && video_artifacts && video_artifacts->read_png(checkpoint_artifact, checkpoint_png)) image = base64::encode(checkpoint_png.data(), checkpoint_png.size());
            // The videos endpoint refuses to guess when several models are
            // installed, so name one explicitly: an explicit "model" on the
            // render request wins, then the pipeline's model field, then the
            // distilled 22B DiT default that every deployment ships.
            // Prefer the deployment's configured video model even when the
            // pipeline has references. On 48.92 that is the pre-merged,
            // reference-capable ltx25-v1.1-Q8_0.gguf; forcing
            // the separate 22B + LoRA pair here overrode that working model and
            // left reference pipelines stuck during the adapter merge.
            const bool has_references = snapshot.contains("references") &&
                snapshot["references"].is_array() && !snapshot["references"].empty();
            const char * configured_video = std::getenv("LLAMA_VIDEO_MODEL");
            const bool configured_model = configured_video && *configured_video;
            const std::string default_video_model = configured_model
                ? std::string(configured_video)
                : std::string("ltx2-22b-distilled-dit-q4_k_m.gguf");
            // A configured MSR model is pre-merged. Only supply the separate
            // adapter for the fallback base checkpoint.
            const std::string default_video_lora = has_references && !configured_model
                ? std::string("ltx25-msr-v1.gguf") : std::string();
            std::string video_model = json_value(render_options, "model", json_value(snapshot, "video_model", default_video_model));
            if (video_model.empty()) video_model = default_video_model;
            if (video_model.rfind(".gguf") == std::string::npos) video_model += ".gguf";
            // THE ADAPTER IS PART OF THE SEGMENT'S MODEL IDENTITY: a pipeline
            // that renders with MSR references must pin the MSR LoRA, or the
            // implicit load serves the bare model and every reference-carrying
            // segment is refused. render_options wins, then the pipeline
            // record, then nothing.
            std::string video_lora = json_value(render_options, "lora", json_value(snapshot, "video_lora", default_video_lora));
            // An EMPTY pin is not a pin: a pipeline created without a render
            // model carries "" in video_model/video_lora, and json_value()
            // happily returns that empty string over the fallback. Treat "" as
            // unset so the defaults above apply.
            if (video_lora.empty()) video_lora = default_video_lora;
            // DURATION COMES FROM THE SHOT, NOT THE MODEL DEFAULT. Snap to the
            // LTX grid rule (1 + multiple of 8), clamped to [1, 2881].
            const double fps = json_value(snapshot, "fps", 24.0);
            int frames = std::max(1, (int) std::lround((shot_end - shot_start) * fps));
            frames = std::max(1, std::min(frames, 2881));
            if (frames > 1) { const int grid = (frames - 1 + 7) / 8 * 8; frames = 1 + grid; }
            json request = {{"prompt", json_value(cp, "prompt", json_value(snapshot, "description", std::string())) + continuity_suffix(json_value(cp, "continuity", json::object()))}, {"fps", fps}, {"frames", frames}, {"model", video_model}, {"response_format", "b64_json"}};
            // EXPLICIT SEGMENT GEOMETRY: a pipeline-declared canvas travels
            // with the render request instead of hiding in the model default,
            // and continuation segments pin the same value the carried tail
            // was rendered at so the endpoint's carry-size equality check
            // passes. render_options wins, then the pipeline record, then the
            // endpoint default.
            {
                const std::string canvas = json_value(render_options, "size",
                    json_value(snapshot, "video_size", std::string()));
                if (!canvas.empty()) request["size"] = canvas;
            }
            if (!video_lora.empty()) request["lora"] = video_lora;
            // ── QUALITY KNOBS: negative prompt, guidance, steps, seed ───────
            //
            // These were absent, and their absence is a large part of why
            // pipeline renders looked worse than a direct /v1/videos call:
            //
            //  * NEGATIVE PROMPT. Each shot already carries one (the planner
            //    writes "blurry, flicker, malformed motion, ..."), and the
            //    checkpoint stills use it, but the video segment dropped it.
            //    Passing it lets the render steer away from exactly the
            //    artifacts the user is seeing.
            //
            //  * CFG. cfg_scale defaults to 0 (single-branch, no guidance).
            //    The dev/pre-trained LTX-2.5 checkpoints ghost the subject
            //    without it. The DISTILLED checkpoints are the opposite: CFG
            //    was distilled OUT of them, so forcing it back on runs the DiT
            //    twice for no benefit and pushes the output toward the hazy,
            //    oversharpened look CFG produces on a model not trained to use
            //    it (2026-09-27, ltx2-22b-distilled-msr-f16.gguf at cfg=3:
            //    "miasma" and camera-scale artifacts the user flagged). So a
            //    distilled video model silently drops an inherited cfg_scale
            //    here rather than passing it through -- this is the one place
            //    every render path funnels through, so it is the one place
            //    that has to know.
            //
            //  * STEPS. Passed through when the pipeline sets it. LinearQuadratic
            //    checkpoints warn past 8, so the default stays unset (model
            //    default); this only carries an explicit override.
            //
            //  * SEED. A fixed per-pipeline base seed makes fresh segments
            //    reproducible so identity and style stop shimmering between
            //    the four-second clips. Continuation segments keep seed 0
            //    (their frame 0 is the carried tail, so the seed only drives
            //    the appended frames; a constant keeps them consistent too).
            //    render_options wins, then the pipeline record.
            {
                const std::string shot_negative = json_value(shot, "negative_prompt", std::string());
                const std::string neg = json_value(render_options, "negative_prompt",
                    json_value(snapshot, "negative_prompt", shot_negative));
                if (!neg.empty()) request["negative_prompt"] = neg;

                const double cfg = json_value(render_options, "cfg_scale",
                    json_value(snapshot, "cfg_scale", 0.0));
                const bool video_model_is_distilled =
                    video_model.find("distilled") != std::string::npos;
                if (cfg > 0.0 && video_model_is_distilled) {
                    static thread_local std::string warned_for;
                    if (warned_for != video_model) {
                        warned_for = video_model;
                        fprintf(stderr, "post_video_pipeline_render: cfg_scale=%.2f requested but "
                                        "'%s' is a distilled checkpoint -- CFG was distilled out of "
                                        "it, so this render drops it rather than degrading output\n",
                                cfg, video_model.c_str());
                    }
                } else if (cfg > 0.0) {
                    request["cfg_scale"] = cfg;
                }

                const int steps = json_value(render_options, "steps",
                    json_value(snapshot, "steps", 0));
                if (steps > 0) request["steps"] = steps;
            }
            // CONTINUITY ACROSS SHOTS, not just inside one. Shots after the
            // first chain onto the previous segment's latent tail ('continue'),
            // which is why consecutive shots stop reading as hard cuts. The
            // first shot keeps its checkpoint image; a continued clip's first
            // frame IS the previous shot's tail, so its own start keyframe is
            // dropped and its remaining checkpoints stay in 'references' as
            // guidance.
            // Continue from the preceding latent tail so the split is not a
            // visible hard cut. References are staged anew for EVERY segment
            // below, so `continue` preserves motion while MSR reasserts face,
            // skin tone and wardrobe at each four-second boundary.
            // A SHOT MAY OPEN ON A CUT. Without this every shot continued the
            // previous tail, so a storyboard could never change camera or
            // framing and a whole film read as one drifting take. A shot whose
            // `transition` is "cut" starts fresh from its own approved
            // checkpoint still instead; its later four-second parts continue
            // as before. Absent or any other value keeps the continuous chain.
            const bool opens_on_cut = json_value(shot, "_opens_shot", false) &&
                json_value(shot, "transition", std::string()) == "cut";
            const bool chain_previous = index > 0 && previous_segment_ok && !opens_on_cut && !force_cut[si];
            if (!chain_previous) {
                // A FRESH SEGMENT GETS A STABLE, DETERMINISTIC SEED. Without a
                // pinned seed every four-second clip drew fresh noise, so the
                // subject's face, wardrobe and skin tone shimmered from clip to
                // clip even with the MSR reference reasserted. Derive the seed
                // from a per-pipeline base plus the source shot index: stable
                // across re-renders of the same pipeline, distinct per shot so
                // shots are not identical noise. render_options / pipeline may
                // pin an explicit base; otherwise a fixed constant is used.
                long long base_seed = (long long) json_value(render_options, "seed",
                    json_value(snapshot, "seed", (long long) 424242));
                if (base_seed < 0) base_seed = 424242;
                request["seed"] = base_seed + (long long) source_shot_index + seed_bump[si];
            }
            // A CUT SHOT'S STILL IS A REFERENCE, NOT FRAME 0. Pinned as the
            // image-to-video start frame, a flat storyboard still was held for
            // exactly one frame and the model then reframed into its own
            // rendering, a one-frame flash at nearly every cut
            // (vp-1398958485561730). Passed as an MSR reference instead, the
            // first generated frame already follows the still's composition
            // and there is nothing to flash (measured frame 0->1 change 20.8
            // against 65.0 pinned, same seed and shot). Only when the pipeline
            // carries named references, i.e. renders on an MSR-capable model.
            if (!chain_previous && has_references) image.clear();
            const int fresh_frames = frames;
            const long long fresh_seed = [&]() {
                long long b = (long long) json_value(render_options, "seed", json_value(snapshot, "seed", (long long) 424242));
                return (b < 0 ? 424242 : b) + (long long) source_shot_index + seed_bump[si];
            }();
            const std::string fresh_image = checkpoint_png.empty() ? std::string()
                : base64::encode(checkpoint_png.data(), checkpoint_png.size());
            if (chain_previous) {
                request["continue"] = true;
                request["seed"] = 0;
                // 'continue' refuses an image: frame 0 IS the previous shot's
                // tail. Drop the start keyframe and keep the rest of the shot's
                // checkpoints as references so the subject still guides motion.
                image.clear();
                // A continued clip adds whole latent frames (8 pixel frames each
                // on LTX-2.5) after the carried tail, so its frame count must be
                // a positive MULTIPLE OF 8, not the 1+8k grid a fresh clip uses.
                // Snap the shot's OWN duration, not the 1+8k count above: a 4 s
                // shot is 96 new frames, and rounding 97 up gave 104, so every
                // continued shot ran 4.33 s and a 120 s pipeline came out
                // 130.5 s (vp-1195234524239137, 2026-09-29).
                frames = (int) std::lround((shot_end - shot_start) * fps / 8.0) * 8;
                frames = std::max(8, std::min(frames, 2880));
                request["frames"] = frames;
            }
            // Labeled references ride along so every segment render conditions
            // on the same subjects the checkpoints used.
            json ref_array = json::array();
            json reference_labels = json::array();
            // MSR has five ordered slots. Reserve them for the user's named
            // identities FIRST; generated checkpoint stills are optional scene
            // guidance and must never crowd a subject out of its own render.
            if (snapshot.contains("references") && snapshot["references"].is_array()) {
                for (const auto & r : snapshot["references"]) {
                    if (ref_array.size() >= LLAMA_LTX2_MAX_REFERENCES) break;
                    const std::string label = json_value(r, "label", std::string());
                    std::string bytes;
                    if (video_artifacts && video_artifacts->read_png(json_value(r, "id", std::string()), bytes)) {
                        ref_array.push_back(base64::encode(bytes));
                        reference_labels.push_back(label);
                    }
                }
            }
            // Fill only spare MSR slots with later checkpoint stills. These
            // support scene continuity but can never displace named references
            // or exceed the adapter's hard capacity.
            // A CONTINUED segment has no start image, so its shot's first
            // checkpoint rides as a reference too. Starting at 1 regardless
            // meant a one-checkpoint shot that continued never saw its own
            // storyboard still at all -- only its prompt.
            for (size_t ci = image.empty() ? 0 : 1; ci < shot_checkpoints.size() &&
                 ref_array.size() < LLAMA_LTX2_MAX_REFERENCES; ++ci) {
                const std::string later_artifact = json_value(shot_checkpoints[ci], "artifact_id", std::string());
                std::string later_png;
                if (!later_artifact.empty() && video_artifacts &&
                    video_artifacts->read_png(later_artifact, later_png))
                    ref_array.push_back(base64::encode(later_png.data(), later_png.size()));
            }
            if (!ref_array.empty()) {
                request["references"] = ref_array;
                // LTX MSR consumes image tensors, while the text encoder only
                // sees the prompt. Put the user-assigned labels in that prompt
                // too: this binds the named subject in each shot to the same
                // ordered MSR image slot instead of silently dropping labels.
                request["reference_labels"] = reference_labels;
                std::string labels;
                for (const auto & value : reference_labels) {
                    if (value.is_string() && !value.get<std::string>().empty()) {
                        labels += (labels.empty() ? "" : ", ") + value.get<std::string>();
                    }
                }
                if (!labels.empty()) request["prompt"] = json_value(request, "prompt", std::string()) + "\nReference subjects to preserve: " + labels + ".";
}
            // ── THE SHOT'S LATER STILLS AS KEYFRAMES ─────────────────────────
            //
            // A fresh shot rendered from references alone follows its beats
            // loosely. Its middle and end checkpoint stills now also ride as
            // appended keyframe tokens at their own frames (not frame 0: a
            // pinned start still flashes, see above). Measured on
            // Same seed and shot on GPU: peak frame-to-frame change 9.9
            // with keyframes at 48 and last, against 13.4 with references only,
            // and no step at either keyframe. Continued shots cannot take
            // keyframes (the route refuses the combination); they keep the
            // stills as references only.
            if (!chain_previous && has_references && image.empty() && shot_checkpoints.size() > 1) {
                int cw = 768, ch = 512;
                { int pw = 0, ph = 0; if (request.contains("size") && parse_size(json_value(request, "size", std::string()), pw, ph)) { cw = pw; ch = ph; } }
                json kfs = json::array();
                const double dur = std::max(1e-3, shot_end - shot_start);
                for (size_t ci = 1; ci < shot_checkpoints.size() && kfs.size() < 4; ++ci) {
                    const double off = json_value(shot_checkpoints[ci], "time_seconds", shot_start) - shot_start;
                    if (off <= 0.01 || off > dur + 1e-3) continue;
                    std::string png;
                    if (!video_artifacts || !video_artifacts->read_png(json_value(shot_checkpoints[ci], "artifact_id", std::string()), png)) continue;
                    const std::string fitted = pipeline_fit_png(png, cw, ch);
                    if (fitted.empty()) continue;
                    json kf = {{"image", base64::encode(fitted.data(), fitted.size())}};
                    if (off >= dur - 1e-3) kf["frame"] = "last";
                    else kf["frame"] = std::max(1, std::min(frames - 2, (int) std::lround(off / dur * (frames - 1))));
                    kfs.push_back(std::move(kf));
                }
                if (!kfs.empty()) request["keyframes"] = kfs;
            }
            if (!image.empty()) request["image"] = image;
            static const std::function<bool()> never_stop = [] { return false; };
            server_http_req video_req{{}, {}, "/v1/videos/generations", {}, request.dump(), {}, never_stop};
            auto video_res = video_generator(video_req);
            drain_stream_body(video_res);
            // Identity references are not optional degradation. A retry that
            // strips them can return a plausible video of the wrong person and
            // falsely look successful. Surface the adapter/model mismatch to the
            // pipeline instead so the user can choose an MSR-capable model.
            if (video_res && video_res->status == 400 &&
                video_res->data.find("reference") != std::string::npos) {
                SRV_ERR("video pipeline %s: segment %d refused identity references: %.300s",
                        id_copy.c_str(), index, video_res->data.c_str());
            }
            if (!video_res || video_res->status < 200 || video_res->status >= 300) {
                const int st = video_res ? video_res->status : 0;
                SRV_ERR("video pipeline %s: segment %d generation failed (HTTP %d): %.600s",
                        id_copy.c_str(), index, st, video_res ? video_res->data.c_str() : "(no response)");
                { std::lock_guard<std::mutex> l(g_pipeline_mtx); auto cur=g_video_pipelines.find(id_copy); if(cur!=g_video_pipelines.end()){cur->second["status"]="failed";cur->second["error"]="video segment generation failed";db_video_pipeline_save(db,id_copy,cur->second);} return false; }
            }
            // ── COHERENCE GATE ───────────────────────────────────────────────
            //
            // LTX sometimes cuts inside a clip: from the carried frames when a
            // continue prompt restages the scene, or mid-shot on its own, and
            // the latent that straddles the cut decodes as a smear of mixed
            // frames; an impact "flash" can also white the frame out for half
            // a second (vp-1411039911867289, vp-1413935394888487). Measured
            // as the largest mean frame-to-frame change at 96x54: every clean
            // clip measured stayed <= 28.6, the smears and white-outs were
            // 46.7-70.7.
            //  * A continued segment whose first 16 changes exceed 35 cut away
            //    from its carried frames: it is re-rendered as a cut from its
            //    own still (fresh seed, 1+8k frames; the still rides as an MSR
            //    reference, or as the start image without references).
            //  * Any segment whose peak exceeds 40 is re-rendered with another
            //    seed, as a cut, up to twice. The FIRST passing attempt is kept,
            //    otherwise the last: the render context carries the tail of the
            //    last render, so keeping an earlier one would graft the next
            //    continued shot onto frames the film does not contain.
            {
                segment_jumps jm = pipeline_segment_jumps(pipeline_response_mp4(*video_res, video_artifacts.get()));
                const bool head_cut = chain_previous && jm.head > 35.0f;
                if (head_cut || jm.peak > 40.0f) {
                    json retry = request;
                    retry.erase("continue");
                    retry["frames"] = fresh_frames;
                    if (!has_references && !fresh_image.empty()) retry["image"] = fresh_image;
                    for (int attempt = 1; attempt <= 3 && (attempt == 1 ? true : jm.peak > 40.0f); ++attempt) {
                        // Attempt 1 re-renders a continued shot as a cut with the
                        // shot's own seed; later attempts (and a fresh shot's
                        // first retry) move the seed.
                        const bool first_as_cut = attempt == 1 && chain_previous;
                        if (attempt == 3 && !chain_previous) break;   // a fresh shot gets two retries, not three
                        retry["seed"] = fresh_seed + (first_as_cut ? 0 : 7919LL * (chain_previous ? attempt - 1 : attempt));
                        SRV_WRN("video pipeline %s: segment %d incoherent (head %.1f, peak %.1f); re-rendering as a cut, seed %lld",
                                id_copy.c_str(), index, (double) jm.head, (double) jm.peak, (long long) retry["seed"].get<long long>());
                        server_http_req retry_req{{}, {}, "/v1/videos/generations", {}, retry.dump(), {}, never_stop};
                        auto retry_res = video_generator(retry_req);
                        drain_stream_body(retry_res);
                        if (!retry_res || retry_res->status < 200 || retry_res->status >= 300) {
                            SRV_WRN("video pipeline %s: segment %d re-render failed (HTTP %d)", id_copy.c_str(), index, retry_res ? retry_res->status : 0);
                            break;
                        }
                        video_res = std::move(retry_res);
                        jm = pipeline_segment_jumps(pipeline_response_mp4(*video_res, video_artifacts.get()));
                        if (jm.peak <= 40.0f) break;
                    }
                    SRV_INF("video pipeline %s: segment %d kept with head %.1f, peak %.1f", id_copy.c_str(), index, (double) jm.head, (double) jm.peak);
                }
            }
            const std::string segment_id = id_copy + "-segment-" + std::to_string(index++);
            json video_doc = json::parse_no_throw(video_res->data);
            std::string mp4_b64;
            std::string retained_gen_id;
            if (!video_doc.is_discarded() && video_doc.contains("data") && video_doc["data"].is_array() && !video_doc["data"].empty()) {
                const json & v = video_doc["data"][0];
                mp4_b64 = json_value(v, "b64_json", std::string());
                if (mp4_b64.empty() && v.contains("artifact") && v["artifact"].is_object()) {
                    // The render was already retained under its own gen id; the
                    // artifact URL names it. Both stores are in-process, so the
                    // bytes are one read away -- no b64 round-trip needed.
                    const std::string aurl = json_value(v["artifact"], "url", std::string());
                    const size_t gen_start = aurl.find("generations/");
                    const size_t gen_end = aurl.find("/artifacts/");
                    if (gen_start != std::string::npos && gen_end != std::string::npos && gen_end > gen_start)
                        retained_gen_id = aurl.substr(gen_start + std::string("generations/").length(), gen_end - gen_start - std::string("generations/").length());
                }
            }
            json segment = {{"id", segment_id}, {"checkpoint_id", json_value(cp, "id", std::string())}, {"start_seconds", shot_start}, {"end_seconds", shot_end}, {"status", "complete"},
                            // Durable proof of which user identities actually
                            // occupied MSR slots for this segment. Checkpoint
                            // helper images intentionally have no label here.
                            {"reference_labels", reference_labels}, {"reference_count", (int) ref_array.size()}};
            std::string mp4_bytes;
            if (!mp4_b64.empty()) {
                try { mp4_bytes = base64::decode(mp4_b64); } catch (...) { mp4_bytes.clear(); }
            } else if (!retained_gen_id.empty() && video_artifacts) {
                video_artifacts->read(retained_gen_id, mp4_bytes);
            }
            if (!mp4_bytes.empty()) {
                std::vector<uint8_t> bytes(mp4_bytes.begin(), mp4_bytes.end());
                if (!video_artifacts || !video_artifacts->save(segment_id, bytes)) { std::lock_guard<std::mutex> l(g_pipeline_mtx); auto cur=g_video_pipelines.find(id_copy); if(cur!=g_video_pipelines.end()){cur->second["status"]="failed";cur->second["error"]="failed to persist video segment";db_video_pipeline_save(db,id_copy,cur->second);} return false; }
                segment["artifact_id"] = segment_id; segment["artifact_url"] = server_video_artifacts::url(segment_id);
            } else {
                segment["error"] = "video response carried neither b64_json nor a retained artifact";
                SRV_WRN("video pipeline %s: segment %d could not be persisted (no mp4 bytes in response)", id_copy.c_str(), index);
            }
            // READ BEFORE THE MOVE: push_back(std::move(segment)) leaves the
            // local as a null json, and value() on null throws type_error.306
            // -- the crash observed on 48.92 at every segment boundary.
            previous_segment_ok = !json_value(segment, "artifact_id", std::string()).empty();
            if (previous_segment_ok && !retained_gen_id.empty()) last_retained_gen_id = retained_gen_id;
            if (si < segments.size()) segments[si] = std::move(segment); else segments.push_back(std::move(segment));
            { std::lock_guard<std::mutex> l(g_pipeline_mtx); auto cur=g_video_pipelines.find(id_copy); if(cur!=g_video_pipelines.end()){cur->second["progress"]={{"stage","rendering"},{"completed",index},{"total",(int)shots_snapshot.size()}};db_video_pipeline_save(db,id_copy,cur->second);} }
            pipeline_push_event(db, id_copy, json({{"type","segment.completed"},{"index",index}}));
        }
        return true;
        };
        if (!render_range(0, shots_snapshot.size())) return;
        // ── VISION AUDIT, THEN TARGETED RE-RENDERS ──────────────────────────
        //
        // Every segment's first/middle/last frames go to the vision model
        // (pipeline_audit_segment). A failed segment is re-rendered as a cut
        // with a new seed, together with the continuations that hang off its
        // tail (they were denoised from frames that are being replaced), and
        // only those are audited again. The render releases the device for
        // the audit (the chat model has to load) and takes it back to
        // re-render. `audit_rounds` (render options or pipeline, default 2;
        // 0 disables) bounds the loop; what still fails is recorded in
        // `audit_failures` rather than failing the pipeline.
        {
            const int rounds = json_value(render_options, "audit_rounds", json_value(snapshot, "audit_rounds", 2));
            const std::string audit_model = json_value(snapshot, "chat_model", std::string());
            std::vector<bool> needs(segments.size(), true);
            json failures = json::array();
            for (int round = 0; rounds > 0 && chat_generator; ++round) {
                pipeline_device.step_off();
                (void) evict_video_model_if_idle();
                std::vector<size_t> bad;
                failures = json::array();
                int todo = 0, done = 0;
                for (bool b : needs) todo += b ? 1 : 0;
                for (size_t si = 0; si < segments.size(); ++si) {
                    if (!needs[si]) continue;
                    { std::lock_guard<std::mutex> l(g_pipeline_mtx); auto cur = g_video_pipelines.find(id_copy); if (cur != g_video_pipelines.end()) { cur->second["progress"] = {{"stage", "auditing"}, {"round", round + 1}, {"completed", done}, {"total", todo}}; db_video_pipeline_save(db, id_copy, cur->second); } }
                    std::string mp4;
                    if (video_artifacts) video_artifacts->read(json_value(segments[si], "artifact_id", std::string()), mp4);
                    const json verdict = pipeline_audit_segment(chat_generator, audit_model, mp4,
                        json_value(shots_snapshot[si], "prompt", std::string()));
                    segments[si]["audit"] = verdict;
                    SRV_INF("video pipeline %s: audit round %d segment %zu %s %s\n", id_copy.c_str(), round + 1, si,
                            json_value(verdict, "pass", true) ? "PASS" : "FAIL", json_value(verdict, "reason", std::string()).c_str());
                    if (!json_value(verdict, "pass", true)) {
                        bad.push_back(si);
                        failures.push_back({{"segment", (int) si}, {"reason", json_value(verdict, "reason", std::string())}});
                    }
                    done++;
                }
                needs.assign(segments.size(), false);
                if (bad.empty() || round >= rounds) break;
                pipeline_device.step_on("a video pipeline render");
                size_t covered = 0;
                for (size_t b : bad) {
                    if (b < covered) continue;
                    size_t j = b + 1;
                    while (j < shots_snapshot.size() && !force_cut[j] &&
                           !(json_value(shots_snapshot[j], "_opens_shot", false) &&
                             json_value(shots_snapshot[j], "transition", std::string()) == "cut")) ++j;
                    force_cut[b] = true;
                    seed_bump[b] += 104729LL * (round + 1);
                    SRV_WRN("video pipeline %s: audit failed segment %zu; re-rendering segments %zu..%zu\n",
                            id_copy.c_str(), b, b, j - 1);
                    if (!render_range(b, j)) return;
                    for (size_t k = b; k < j; ++k) needs[k] = true;
                    covered = j;
                }
            }
            std::lock_guard<std::mutex> l(g_pipeline_mtx);
            auto cur = g_video_pipelines.find(id_copy);
            if (cur != g_video_pipelines.end()) { cur->second["audit_failures"] = failures; db_video_pipeline_save(db, id_copy, cur->second); }
        }
        // THE FILM IS JOINED BEFORE THE PIPELINE SAYS "complete". The order
        // used to be the other way round, so a client that downloaded
        // full_video the moment status flipped got a 404 for the several
        // seconds the concat takes (vp-1436543900128409). A failed join still
        // does not fail the pipeline: the segments are complete and playable.
        json full_video;
        if (video_artifacts && !segments.empty()) {
            std::vector<std::string> seg_ids;
            for (const auto & s : segments) { const std::string sid = json_value(s, "id", std::string()); if (!sid.empty() && json_value(s, "status", std::string()) == "complete") seg_ids.push_back(sid); }
            if (!seg_ids.empty()) {
                std::string join_error;
                if (video_artifacts->concat(seg_ids, id_copy, join_error)) {
                    full_video = {{"artifact_id", id_copy}, {"url", server_video_artifacts::url(id_copy)}, {"segments", (int)seg_ids.size()}};
                } else { SRV_WRN("video pipeline %s: full-video concat failed: %s", id_copy.c_str(), join_error.c_str()); }
            }
        }
        bool completed = false;
        { std::lock_guard<std::mutex> finish_lock(g_pipeline_mtx); auto finish = g_video_pipelines.find(id_copy); if (finish != g_video_pipelines.end()) { finish->second["segments"] = segments; if (!full_video.is_null()) finish->second["full_video"] = full_video; finish->second["status"] = "complete"; finish->second.erase("error"); finish->second["progress"]={{"stage","complete"},{"completed",(int)segments.size()},{"total",(int)segments.size()}}; db_video_pipeline_save(db, id_copy, finish->second); completed = true; } }
        if (completed)
        pipeline_push_event(db, id_copy, json({{"type","workflow.completed"}}));
        } catch (const std::exception & e) {
            // A worker thread that lets an exception escape terminates the
            // whole process (std::terminate on join). Anything thrown here
            // must fail the PIPELINE and leave the server running instead.
            SRV_ERR("video pipeline %s: worker exception: %s", id_copy.c_str(), e.what());
            { std::lock_guard<std::mutex> l(g_pipeline_mtx); auto cur = g_video_pipelines.find(id_copy); if (cur != g_video_pipelines.end()) { cur->second["status"] = "failed"; cur->second["error"] = std::string("pipeline worker exception: ") + e.what(); db_video_pipeline_save(db, id_copy, cur->second); } }
            pipeline_push_event(db, id_copy, json({{"type","workflow.failed"},{"error", e.what()}}));
        }
        });
        {
            std::lock_guard<std::mutex> worker_lock(pipeline_workers_mtx);
            pipeline_workers.emplace_back(std::move(worker));
        }
        auto out = std::make_unique<server_http_res>(); out->status = 202; out->data = safe_json_to_str(g_video_pipelines[pipeline_id]); return out;
    };
    post_video_pipeline_cancel = [this](const server_http_req & req) -> server_http_res_ptr {
        std::lock_guard<std::mutex> lock(g_pipeline_mtx); auto it = g_video_pipelines.find(req.get_param("id")); if (it == g_video_pipelines.end()) return make_error("pipeline not found", 404); it->second["status"] = "cancelled"; db_video_pipeline_save(db, it->first, it->second); auto out = std::make_unique<server_http_res>(); out->status = 200; out->data = safe_json_to_str(it->second); out->headers["Cache-Control"] = "private, no-store"; return out;
    };
    get_video_pipeline_events = [this](const server_http_req & req) -> server_http_res_ptr {
        const std::string id = req.get_param("id");
        { std::lock_guard<std::mutex> l(g_pipeline_mtx); if (!g_video_pipelines.count(id)) { json persisted = db_video_pipeline_get(db, id); if (persisted.is_null()) return make_error("pipeline not found", 404); g_video_pipelines[id] = persisted; if (g_pipeline_hydrated.insert(id).second && persisted.contains("workflow_events") && persisted["workflow_events"].is_array()) for (const auto & event : persisted["workflow_events"]) if (event.is_string()) g_pipeline_events[id].push_back(event.get<std::string>()); } }
        auto out = std::make_unique<server_http_res>(); out->status=200; out->content_type="text/event-stream"; out->headers["Cache-Control"]="no-cache";
        auto cursor = std::make_shared<size_t>(0);
        out->next = [this,id,cursor](std::string & chunk) mutable -> bool {
            std::lock_guard<std::mutex> l(g_pipeline_mtx);
            auto & events = g_pipeline_events[id];
            if (*cursor < events.size()) { chunk = "data: " + events[(*cursor)++] + "\n\n"; return true; }
            auto it = g_video_pipelines.find(id);
            const std::string status = it == g_video_pipelines.end() ? "failed" : it->second.value("status", "failed");
            if (status == "complete" || status == "failed" || status == "cancelled") { chunk = "data: [DONE]\n\n"; return false; }
            chunk = ": keep-alive\n\n"; return true;
        };
        return out;
    };
    post_video_pipeline_workflow_event = [this](const server_http_req & req) -> server_http_res_ptr {
        const char * token = std::getenv("LLAMA_SEMANTA_WORKFLOW_TOKEN");
        const std::string bearer = req.headers.count("Authorization") ? req.headers.at("Authorization") : std::string();
        const std::string expected = std::string("Bearer ") + (token ? token : "");
        if (!token || !*token || (req.get_param("token") != token && bearer != expected)) return make_error("workflow event authentication failed", 401);
        const std::string id = req.get_param("id");
        json body = json::parse_no_throw(req.body);
        if (body.is_discarded() || !body.is_object()) return make_error("workflow event must be an object", 400);
        const std::string event_id = json_value(body, "event_id", std::string());
        const std::string type = json_value(body, "type", std::string());
        if (event_id.empty() || type.empty()) return make_error("workflow event requires event_id and type", 400);
        std::lock_guard<std::mutex> lock(g_pipeline_mtx);
        auto it = g_video_pipelines.find(id);
        if (it == g_video_pipelines.end()) { json persisted = db_video_pipeline_get(db, id); if (persisted.is_null()) return make_error("pipeline not found", 404); g_video_pipelines[id] = persisted; it = g_video_pipelines.find(id); if (g_pipeline_hydrated.insert(id).second && persisted.contains("workflow_events") && persisted["workflow_events"].is_array()) for (const auto & event : persisted["workflow_events"]) if (event.is_string()) g_pipeline_events[id].push_back(event.get<std::string>()); }
        auto & seen = it->second["workflow_event_ids"]; if (!seen.is_array()) seen = json::array();
        for (const auto & prior : seen) if (prior == event_id) { auto out=std::make_unique<server_http_res>(); out->status=200; out->data=safe_json_to_str(json{{"accepted",true},{"duplicate",true}}); return out; }
        seen.push_back(event_id);
        if (body.contains("progress") && body["progress"].is_object()) it->second["progress"] = body["progress"];
        if (type == "workflow.completed") it->second["status"] = "complete";
        else if (type == "workflow.failed") { it->second["status"] = "failed"; it->second["error"] = json_value(body, "error", std::string("workflow failed")); }
        else if (type == "workflow.cancelled") it->second["status"] = "cancelled";
        const std::string event_json = body.dump(); g_pipeline_events[id].push_back(event_json); constexpr size_t max_events = 1000; if (g_pipeline_events[id].size() > max_events) g_pipeline_events[id].erase(g_pipeline_events[id].begin(), g_pipeline_events[id].end() - max_events); it->second["workflow_events"] = json::array(); for (const auto & event : g_pipeline_events[id]) it->second["workflow_events"].push_back(event); db_video_pipeline_save(db, id, it->second);
        auto out=std::make_unique<server_http_res>(); out->status=202; out->data=safe_json_to_str(json{{"accepted",true},{"duplicate",false}}); return out;
    };
    get_video_checkpoint_artifact = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string bytes; if (!video_artifacts || !video_artifacts->read_png(req.get_param("id"), bytes)) return make_error("Checkpoint artifact not found", 404);
        // immutable is HONEST only when the url carries the content version.
        // A url without it names a file that "Regenerate" rewrites in place, so
        // caching it for a year pins the browser to the first render forever
        // (2026-09-25). Un-versioned callers get revalidated instead.
        auto out = std::make_unique<server_http_res>(); out->status=200; out->content_type="image/png"; out->data=std::move(bytes); out->headers["Cache-Control"] = req.get_param("v").empty() ? std::string("private, no-cache") : std::string("private, max-age=31536000, immutable"); return out;
    };

    // Beside the image artifacts, under the same cache root and the same
    // per-port split, so one host serving two ports cannot mix its clips.
    video_artifacts = std::make_shared<server_video_artifacts>(
        (std::filesystem::path(fs_get_cache_directory()) / "videos" / std::to_string(params.port)).string());

    // GET /v1/videos/generations/:id/artifacts/0
    //
    // ONE ARTIFACT, INDEX 0, for symmetry with the image route rather than
    // because a clip could have siblings: a caller that has learned the image
    // shape can read this one without learning a second shape.
    this->get_video_artifact = [this](const server_http_req & req) -> server_http_res_ptr {
        const auto index = req.get_param("index");
        if (index != "0") return make_error("Video artifact not found", 404);
        auto res = std::make_unique<server_http_res>();
        if (!video_artifacts || !video_artifacts->read(req.get_param("id"), res->data))
            return make_error("Video artifact not found", 404);
        res->status = 200;
        res->content_type = "video/mp4";
        res->headers["Cache-Control"] = "private, no-store";
        res->headers["X-Content-Type-Options"] = "nosniff";
        // BYTE RANGES. A <video> element seeks, and Chrome's media loader asks
        // for `Range: bytes=N-` before it reports metadata for a large file;
        // answering every range with the whole body at 200 left a minute-long
        // pipeline film unseekable, and headless Chrome never fired
        // loadedmetadata on it (2026-09-29, 58 MB mp4). cpp-httplib does the
        // range work itself -- validation with a 416, single and multipart
        // slicing, Content-Range -- but only for a 206, and it slices the body
        // it is given. So hand it the whole body and say 206.
        res->headers["Accept-Ranges"] = "bytes";
        for (const auto & [k, v] : req.headers) {
            std::string lk = k;
            for (auto & c : lk) c = (char) tolower((unsigned char) c);
            if (lk == "range" && v.rfind("bytes=", 0) == 0) { res->status = 206; break; }
        }
        return res;
    };

    // GET /v1/videos/generations/:id/thumbnail and
    // GET /v1/video-pipelines/checkpoints/:id/thumbnail: cached JPEG previews
    // (server-thumbnails.h), so a page shows sixteen clips as sixteen small
    // images and fetches a clip only when it is played.
    auto thumbnail_response = [](std::string && jpeg, const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->content_type = "image/jpeg";
        res->data = std::move(jpeg);
        res->headers["Cache-Control"] = req.get_param("v").empty()
            ? std::string("private, no-cache")
            : std::string("private, max-age=31536000, immutable");
        res->headers["X-Content-Type-Options"] = "nosniff";
        return res;
    };
    this->get_video_thumbnail = [this, thumbnail_response](const server_http_req & req) -> server_http_res_ptr {
        std::string jpeg;
        if (!video_artifacts || !video_artifacts->thumbnail(req.get_param("id"), jpeg))
            return make_error("Video thumbnail not found", 404);
        return thumbnail_response(std::move(jpeg), req);
    };
    this->get_video_checkpoint_thumbnail = [this, thumbnail_response](const server_http_req & req) -> server_http_res_ptr {
        std::string jpeg;
        if (!video_artifacts || !video_artifacts->checkpoint_thumbnail(req.get_param("id"), jpeg))
            return make_error("Checkpoint thumbnail not found", 404);
        return thumbnail_response(std::move(jpeg), req);
    };

    post_ltx2_training_asset = [this](const server_http_req & req) -> server_http_res_ptr {
        json body = json::parse_no_throw(req.body);
        if (body.is_discarded() || !body.is_object()) return make_error("asset body must be a JSON object", 400);
        const std::string id = json_value(body, "id", std::string());
        const std::string sha = json_value(body, "sha256", std::string());
        const std::string uri = json_value(body, "uri", std::string());
        const std::string payload_b64 = json_value(body, "payload", std::string());
        const std::string base = json_value(body, "base_model_sha256", std::string());
        const std::string enc = json_value(body, "encoder_sha256", std::string());
        const std::string vae = json_value(body, "vae_sha256", std::string());
        if (id.empty() || sha.empty() || uri.empty() || payload_b64.empty() || base.empty() || enc.empty() || vae.empty())
            return make_error("asset requires id, sha256, uri, payload, and model provenance hashes", 400);
        ltx2_asset_manifest manifest{base, enc, vae, {}};
        ltx2_asset a{id, sha, uri, ltx2_asset_role::reference_image, -1, -1};
        const std::string role = json_value(body, "role", std::string("reference_image"));
        if (role == "conditioning_frame") a.role = ltx2_asset_role::conditioning_frame;
        else if (role == "evaluation_frame") a.role = ltx2_asset_role::evaluation_frame;
        else if (role == "target_clip") a.role = ltx2_asset_role::target_clip;
        else if (role == "target_image") a.role = ltx2_asset_role::target_image;
        else if (role != "reference_image") return make_error("unknown asset role", 400);
        a.frame = json_value(body, "frame", -1);
        a.timestamp_seconds = json_value(body, "timestamp_seconds", -1.0);
        manifest.assets.push_back(a);
        std::string err;
        ltx2_asset_store store(this->params.models_dir);
        // Bound the encoded input before decoding, then verify the actual file bytes.
        if (payload_b64.size() > 128u * 1024u * 1024u) return make_error("asset payload exceeds 128 MiB encoded limit", 413);
        std::string payload;
        try {
            payload = base64::decode(payload_b64);
        } catch (const std::exception &) {
            return make_error("asset payload must be canonical base64", 400);
        }
        if (payload.empty() || base64::encode(payload.data(), payload.size()) != payload_b64)
            return make_error("asset payload must be canonical base64", 400);
        if (diffusion_train_bytes_sha256(payload) != sha) return make_error("asset SHA-256 does not match payload", 400);
        if (a.role != ltx2_asset_role::target_clip) {
            const auto * bytes = reinterpret_cast<const unsigned char *>(payload.data());
            if (!llama_image_info_from_memory(bytes, payload.size(), &a.width, &a.height) ||
                a.width <= 0 || a.height <= 0 || static_cast<int64_t>(a.width) * a.height > 16777216)
                return make_error("asset must be a decodable image with at most 16 megapixels", 400);
            auto decoded = llama_image_load_from_memory_channels(bytes, payload.size(), 3);
            if (!decoded.data) return make_error("asset image decoding failed", 400);
            llama_image_free(&decoded);
        }
        if (!store.create(a, manifest, payload, err)) return make_error(err, 400);
        auto res = std::make_unique<server_http_res>(); res->status = 201;
        res->data = safe_json_to_str(json{{"id", id}, {"status", "retained"}}); return res;
    };
    get_ltx2_training_assets = [this](const server_http_req &) -> server_http_res_ptr {
        ltx2_asset_store store(this->params.models_dir); json data = json::array();
        for (const auto & id : store.list()) { auto m = store.metadata(id); if (m) data.push_back(json::parse_no_throw(*m)); }
        auto res = std::make_unique<server_http_res>(); res->status = 200; res->data = safe_json_to_str(json{{"data",data}}); return res;
    };
    get_ltx2_training_asset = [this](const server_http_req & req) -> server_http_res_ptr {
        const std::string id = req.get_param("id");
        ltx2_asset_store store(this->params.models_dir);
        const auto meta = store.metadata(id); if (!meta) return make_error("asset not found", 404);
        const auto payload = store.payload(id); if (!payload) return make_error("asset payload missing", 500);
        json m = json::parse_no_throw(*meta); if (m.is_discarded()) return make_error("asset metadata is corrupt", 500);
        m["payload"] = base64::encode(payload->data(), payload->size());
        auto res = std::make_unique<server_http_res>(); res->status = 200; res->data = safe_json_to_str(m); return res;
    };
    delete_ltx2_training_asset = [this](const server_http_req & req) -> server_http_res_ptr {
        const std::string id = req.get_param("id");
        ltx2_asset_store store(this->params.models_dir);
        std::lock_guard<std::mutex> lock(g_ltx2_training_store_mtx);
        ltx2_dataset_store datasets(this->params.models_dir);
        for (const auto & dataset_id : datasets.list()) {
            const auto document = datasets.read(dataset_id);
            if (!document) return make_error("cannot verify dataset references", 409);
            const auto dataset = json::parse_no_throw(*document);
            if (dataset.is_discarded() || !dataset.is_object()) return make_error("cannot verify corrupt dataset references", 409);
            if (!dataset.contains("schema_version") || dataset["schema_version"] != 1)
                return make_error("legacy dataset must be recreated before deleting assets", 409);
            for (const auto & reference : dataset.at("reference_ids")) {
                if (reference == id) return make_error("asset is referenced by dataset " + dataset_id, 409);
            }
            for (const char * role : {"targets", "conditioning", "evaluation"}) {
                for (const auto & entry : dataset.at(role)) {
                    if (entry.at("asset_id") == id) return make_error("asset is referenced by dataset " + dataset_id, 409);
                }
            }
        }
        if (!store.remove(id)) return make_error("asset not found", 404);
        auto res = std::make_unique<server_http_res>(); res->status = 200; res->data = safe_json_to_str(json{{"id",id},{"deleted",true}}); return res;
    };
    post_ltx2_training_dataset = [this](const server_http_req & req) -> server_http_res_ptr {
        json b = json::parse_no_throw(req.body); if (b.is_discarded() || !b.is_object()) return make_error("dataset body must be a JSON object",400);
        ltx2_dataset d; d.id=json_value(b,"id",std::string()); d.base_hash=json_value(b,"base_model_sha256",std::string()); d.encoder_hash=json_value(b,"encoder_sha256",std::string()); d.vae_hash=json_value(b,"vae_sha256",std::string());
        if (b.contains("reference_ids")) {
            if (!b["reference_ids"].is_array()) return make_error("reference_ids must be an array of strings", 400);
            for (const auto & reference : b["reference_ids"]) {
                if (!reference.is_string()) return make_error("reference_ids must be an array of strings", 400);
                d.reference_ids.push_back(reference.get<std::string>());
            }
        }
        auto parse_entries=[&](const char *key,std::vector<ltx2_dataset_entry>& out){if(!b.contains(key))return true;if(!b[key].is_array())return false;for(const auto &x:b[key]){if(!x.is_object())return false;out.push_back({json_value(x,"asset_id",std::string()),json_value(x,"caption",std::string()),json_value(x,"frame",-1),json_value(x,"timestamp_seconds",-1.0)});}return true;};
        if(!parse_entries("targets",d.targets)||!parse_entries("conditioning",d.conditioning)||!parse_entries("evaluation",d.evaluation)) return make_error("dataset entry lists must be arrays of objects",400);
        const int frames = json_value(b, "frames", 0);
        const double fps = json_value(b, "fps", 0.0);
        std::string err;
        std::lock_guard<std::mutex> lock(g_ltx2_training_store_mtx);
        ltx2_asset_store assets(this->params.models_dir);
        auto validate_asset = [&](const std::string & id, ltx2_asset_role role, bool target) {
            const auto document = assets.metadata(id);
            if (!document) { err = "dataset asset not found: " + id; return false; }
            const auto asset = json::parse_no_throw(*document);
            if (!asset.is_object()) { err = "corrupt asset metadata: " + id; return false; }
            if (json_value(asset, "base_model_sha256", std::string()) != d.base_hash ||
                json_value(asset, "encoder_sha256", std::string()) != d.encoder_hash ||
                json_value(asset, "vae_sha256", std::string()) != d.vae_hash) {
                err = "asset model provenance mismatch: " + id; return false;
            }
            const int actual_role = json_value(asset, "role", -1);
            if (actual_role != static_cast<int>(role) &&
                !(target && actual_role == static_cast<int>(ltx2_asset_role::target_image))) {
                err = "asset role incompatible with dataset entry: " + id; return false;
            }
            return true;
        };
        for (const auto & id : d.reference_ids)
            if (!validate_asset(id, ltx2_asset_role::reference_image, false)) return make_error(err, 400);
        for (const auto & entry : d.targets)
            if (!validate_asset(entry.asset_id, ltx2_asset_role::target_clip, true)) return make_error(err, 400);
        for (const auto & entry : d.conditioning)
            if (!validate_asset(entry.asset_id, ltx2_asset_role::conditioning_frame, false)) return make_error(err, 400);
        for (const auto & entry : d.evaluation)
            if (!validate_asset(entry.asset_id, ltx2_asset_role::evaluation_frame, false)) return make_error(err, 400);
        ltx2_dataset_store ds(this->params.models_dir); if(!ds.create(d,frames,fps,err)) return make_error(err,400); auto res=std::make_unique<server_http_res>();res->status=201;res->data=safe_json_to_str(json{{"id",d.id},{"status","retained"}});return res;
    };
    get_ltx2_training_datasets = [this](const server_http_req &) -> server_http_res_ptr {
        ltx2_dataset_store ds(this->params.models_dir); json a=json::array(); for(const auto &id:ds.list()){auto x=ds.read(id);if(x){auto j=json::parse_no_throw(*x);if(!j.is_discarded())a.push_back(j);}} auto res=std::make_unique<server_http_res>();res->status=200;res->data=safe_json_to_str(json{{"data",a}});return res;
    };
    get_ltx2_training_dataset = [this](const server_http_req & req) -> server_http_res_ptr {
        ltx2_dataset_store ds(this->params.models_dir); auto x=ds.read(req.get_param("id")); if(!x)return make_error("dataset not found",404); auto j=json::parse_no_throw(*x); if(j.is_discarded())return make_error("dataset manifest is corrupt",500); auto res=std::make_unique<server_http_res>();res->status=200;res->data=safe_json_to_str(j);return res;
    };

    // TEST HOOK, the mirror of LLAMA_TEST_FAKE_TRAINING_JOB. Latches the
    // video-activity flag with no render behind it, because observing the
    // training-refuses-under-a-render direction for real needs a loaded video
    // model and a render that runs for minutes. Never cleared: the process is
    // a test server.
    if (const char * e = getenv("LLAMA_TEST_FAKE_VIDEO_RENDER")) {
        if (e[0] && strcmp(e, "0") != 0) {
            // Deliberately un-guarded: the entry is never removed, which is
            // the whole point of a fake render.
            (void) video_activity_add("a video render (LLAMA_TEST_FAKE_VIDEO_RENDER)");
            LOG_WRN("%s: LLAMA_TEST_FAKE_VIDEO_RENDER is set -- the video path holds the "
                    "GPU and /v1/diffusion/training/jobs will answer 409\n", __func__);
        }
    }

    // Load video model if specified in params
    // Prefer video_model, fall back to diffusion_model
    std::string model_path = params.video_model;
    if (model_path.empty()) {
        model_path = params.diffusion_model;
    }

    if (!model_path.empty()) {
        // Try to load as video model - if it fails, that's okay,
        // it might be an image-only model
        if (!video_ctx.load(model_path)) {
            LOG_WRN("%s: failed to load video diffusion model from '%s', video endpoints will return errors\n", __func__, model_path.c_str());
        }
    }

    //
    // POST /v1/videos/generations
    //
    // Text-to-video generation endpoint (AnimateDiff style)
    //
    // Request body:
    // {
    //   "prompt": "a cat walking in a garden",
    //   "model": "animatediff-sd15|animatediff-sdxl|cogvideo",
    //   "frames": 16,                  // optional; DEFAULTS TO THE MODEL'S OWN
    //                                  // recommended count (16 AnimateDiff,
    //                                  // 25 LTX), never to a fixed constant.
    //                                  // A count the model cannot decode is a
    //                                  // 400 naming the nearest valid one.
    //   "fps": 8,                      // frames per second
    //   "size": "512x512",             // WxH format
    //   "response_format": "url|b64_json|frames",  // how to return the video
    //   "negative_prompt": "...",      // optional
    //   "steps": 25,                   // optional, number of denoising steps
    //   "cfg_scale": 7.5,              // optional, classifier-free guidance
    //   "seed": -1,                    // optional, random seed
    //   "enhance_prompt": true         // optional, LTX-2.5 prompt enhancement
    // }
    //
    // PROMPT ENHANCEMENT (LTX-2.5). When the server was started with
    // --video-prompt-enhancer-model, a short request is expanded by that model
    // under LTX-2.5's own system prompt into the 150-220 word single-paragraph
    // caption the video model was trained on, and THAT is what reaches the text
    // encoder. Default: on when an enhancer is configured (the reference
    // configuration), off when one is not. "enhance_prompt": false forces it
    // off for one request; true forces it on. Three response fields report it,
    // in every response_format:
    //
    //     "revised_prompt":         "<the caption actually generated from>",
    //     "prompt_enhanced":        true,
    //     "prompt_enhancer_status": "ok|ok_text_only|clamped|over_band|resampled|
    //                                too_short|failed|unavailable|disabled",
    //         `ok_text_only` -- an image request, whose caption this text-only
    //             enhancer wrote WITHOUT seeing the image (the reference's sees it).
    //         `over_band`    -- accepted, but ABOVE the word ceiling: no attempt
    //             landed in band and no sentence boundary allowed a clamp. Distinct
    //             from `clamped` on purpose; a client reading "clamped" is entitled
    //             to conclude the caption is in band, and this one is not.
    //     "prompt_enhanced_words":  187        // only when prompt_enhanced
    //
    // `revised_prompt` was previously an echo of the request's `prompt`; it is
    // now the caption, which is the same string whenever enhancement did not
    // run. `prompt_enhanced` false with status "too_short" or "failed" means
    // the enhancer ran and its output was REJECTED -- generation fell back to
    // the raw prompt rather than conditioning on a caption that missed the
    // band.
    //
    // Response (b64_json):
    // {
    //   "created": 1234567890,
    //   "data": [{
    //     "b64_json": "<base64 encoded video>",
    //     "format": "mp4"
    //   }]
    // }
    //
    // Response (frames):
    // {
    //   "created": 1234567890,
    //   "data": [{
    //     "frames": ["<base64 png>", "<base64 png>", ...],
    //     "fps": 8
    //   }]
    // }
    //
    // AUDIO. A model that generates a soundtrack (LTX-2.5 is the only one) adds
    // three more fields to the same data object, in EVERY response_format:
    //
    //     "audio":              "<base64 16-bit PCM WAV>",
    //     "audio_format":       "wav",
    //     "audio_sample_rate":  48000,
    //     "audio_in_container": true
    //
    // `audio_in_container` says whether the track is inside the mp4 the `url` /
    // `b64_json` paths return. It is DERIVED from the writer's own state, not
    // declared: true when an AAC stream was really muxed into the container
    // that is being returned, false for `response_format=frames`, for an mp4
    // encode that fell back to frames, and for a build whose FFmpeg cannot
    // encode AAC. The `audio` field is emitted either way, so a client that
    // sees false is told outright that it must play the track alongside rather
    // than finding out by listening.
    //
    // They are ABSENT for every model that produces no audio, so a client
    // written against the schema above is unaffected. The rate is the decoder's,
    // not a constant -- read it rather than assuming 48000.
    //
    this->post_videos_generations = [this](const server_http_req & req) -> server_http_res_ptr {
        // CLAIMED FIRST, CHECKED SECOND, AND FOR THE WHOLE HANDLER.
        //
        // A training job holds the GPU, and a video render would compete for the
        // VRAM the training memory gate measured as free. But the render is not
        // the only allocation this handler makes: it also loads the model
        // IMPLICITLY -- `resolve_and_load_video_model` below, and the registry
        // autoselect after it, both call swap_model and pull multiple GB in
        // before a generation slot is ever acquired. Review finding: that load
        // sat entirely outside the latch, so training could start in the middle
        // of it and the memory gate would read a free-VRAM number that the load
        // was in the middle of invalidating.
        //
        // One claim, taken here, covering resolution, the implicit load and the
        // render alike, and released on every exit path. It is renamed once the
        // model is known rather than dropped and re-taken.
        //
        // WHAT THIS COSTS A REQUEST THAT GOES ON TO BE REFUSED, stated honestly
        // because the bound is NOT the small one that holds on
        // /v1/videos/models/load. That route claims across a registry lookup and
        // nothing else. This one claims across everything above the render:
        // JSON parsing, the base64 decode of any supplied image (bounded only by
        // the request body), prompt enhancement when it is enabled, and
        // `resolve_and_load_video_model` -- which takes `video_ctx.mtx`, a lock a
        // render holds for its ENTIRE run. So a request that is ultimately
        // rejected with a 400 can still hold the device claim for as long as
        // another render takes, and during that time a training job is refused.
        //
        // Accepted, because the alternative is the bug: any claim taken later
        // than this leaves the multi-GB implicit load outside the latch. The
        // exposure is bounded in practice by the same one-render-at-a-time rule
        // that bounds everything else on this route, not by a small constant --
        // do not read a small constant into it.
        video_activity_guard device{ "a video render" };
        if (auto busy = video_claim_then_check(device)) { return busy; }

        // NOTE: the "no model loaded" 503 used to be the very first check here.
        // It now runs *after* model resolution below, because a request may name
        // a model in the registry and expect it to be loaded on demand (the same
        // contract /v1/images/generations already honours). Checking readiness
        // first would 503 every request on a server that was started without
        // --video-model, which is every router-mode host. For a request that
        // does not resolve a model, the identical 503 is still returned.

        // Fast-path check - actual atomic acquisition happens after validation
        if (video_ctx.is_generating.load()) {
            return make_error("Video generation already in progress", 503);
        }

        // Parse request body
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            return make_error(std::string("Invalid JSON: ") + e.what(), 400);
        }

        // Extract parameters
        std::string prompt = json_value(body, "prompt", std::string());
        if (prompt.empty()) {
            return make_error("'prompt' is required", 400);
        }

        std::string negative_prompt = json_value(body, "negative_prompt", std::string());

        // Model selection.
        //
        // Legacy behaviour (preserved exactly): an empty "model", or one of the
        // five historical family aliases, is metadata only — the served model
        // stays whatever --video-model / --diffusion-model loaded at startup.
        //
        // Anything else is treated as a registry id (the installed filename, which
        // is what server_diffusion_model_registry keys on) or an absolute path, and
        // is resolved + loaded on demand, mirroring /v1/images/generations.
        std::string model = json_value(body, "model", std::string("animatediff"));
        // THE ADAPTER RIDES WITH THE MODEL, same identity contract as the load
        // route: a pipeline (or any caller) can pin the model+LoRA pair it
        // needs, and the implicit load below merges the adapter instead of
        // silently dropping it.
        std::string lora;
        float lora_scale = 1.0f;
        {
            std::string type_err;
            if (!video_req_str(body, "lora", std::string(), lora, type_err) ||
                !video_req_float(body, "lora_scale", 1.0f, lora_scale, type_err)) {
                return make_error(type_err, 400);
            }
        }
        device.rename(video_latch_phrase("a video render", model));
        // `continue` IS ANSWERED BEFORE ANY LOAD. A continued clip chains onto
        // the tail the LOADED context holds; loading (or reloading) a model
        // would discard that tail, so a request that could not be honoured is
        // refused here, by name, without touching the device. The field's
        // other rules (no image, no keyframes, frames a multiple of 8) are
        // checked further down with the rest of the body.
        if (body.contains("continue")) {
            if (!body["continue"].is_boolean()) {
                return make_error("'continue' must be a boolean", 400);
            }
            if (body["continue"].get<bool>()) {
                const int carried = video_ctx.ctx ? llama_video_diffusion_carry_frames(video_ctx.ctx) : 0;
                if (carried <= 0) {
                    return make_error("'continue' was requested but this server holds no previous LTX-2.5 "
                                      "render to continue from (render a first clip on the loaded model, "
                                      "then continue it; a model reload clears it).", 409);
                }
                struct diffusion_model_info info;
                if (!is_legacy_video_model_alias(model) && registry != nullptr &&
                    registry->get_model(model, info) && info.path != video_ctx.model_path_now()) {
                    return make_error("'continue' must name the loaded model ('" + video_ctx.model_path_now() +
                                      "'); loading '" + model + "' would discard the tail to continue from.", 409);
                }
            }
        }
        // ── FREE THE IMAGE MODEL'S VRAM FIRST ───────────────────────────────
        //
        // Before the load, not after: the LTX-2.5 DiT places its forward
        // weights during the load and again per render, and on a full device
        // ltx2_gpu falls back to the CPU silently rather than failing. Measured
        // with the chat's image model resident: 94.4 of 97.9 GiB
        // taken, a 1014 MiB allocation refused, the 22B DiT on the host at 0%
        // GPU. See video_should_evict_image_model in server-video.h.
        //
        // The account it returns rides the response as `device_note`, so a
        // caller learns that its render started slow (image pipeline busy)
        // rather than inferring it from the wall clock.
        std::string device_note = evict_image_model_for_device();

        // AND THE CHAT MODELS. On a router host these are several multi-GB
        // instances, and placing the DiT next to them is what aborted the whole
        // server on 2026-09-16. See set_llm_model_evictor in server-video.h.
        {
            device_note = video_device_note_join(device_note, evict_llm_models_for_device());
        }

        // Covered by `device`: this is the implicit multi-GB load.
        if (!is_legacy_video_model_alias(model)) {
            auto err = resolve_and_load_video_model(model, lora, lora_scale);
            if (err) {
                return err;
            }
        }

        // A request that named NO model (empty, or one of the legacy family
        // aliases) used to mean strictly "serve whatever is already loaded". On
        // a router-mode host started without --video-model that is nothing, so
        // the endpoint 503'd forever -- unless an earlier request happened to
        // name the DiT by filename and left the process warm. Two hosts with
        // byte-identical bundles, units and binaries therefore behaved
        // differently purely by history: a warm node served video and
        // a cold node returned 503. Fall back to the registry so the
        // answer depends on what is INSTALLED, not on request order. Only ever
        // when nothing is loaded -- a resident model is never overridden, which
        // is what preserves the aliases' documented meaning.
        if (!video_ctx.is_ready() && is_legacy_video_model_alias(model) && registry != nullptr) {
            diffusion_model_info picked;
            std::vector<std::string> candidates;
            const auto status = server_video_autoselect(registry->get_models(DIFFUSION_MODEL_VIDEO),
                                                        picked, candidates);
            if (status == SERVER_VIDEO_AUTOSELECT_AMBIGUOUS) {
                std::string list;
                for (size_t i = 0; i < candidates.size(); i++) {
                    list += (i ? ", " : "") + candidates[i];
                }
                return make_error(
                    "This server has " + std::to_string(candidates.size()) + " video models installed "
                    "and the request did not say which to use, so none was chosen for you: " + list +
                    ". Name one in 'model'.", 400);
            }
            if (status == SERVER_VIDEO_AUTOSELECT_OK) {
                LOG_INF("%s: no video model loaded and the request named none; "
                        "auto-selecting the only one installed: '%s'\n",
                        __func__, picked.id.c_str());
                if (!video_ctx.swap_model(picked.path)) {
                    return make_error("Failed to load the installed video model: " + picked.id, 500);
                }
            }
        }

        // Check if a video model is loaded (either from startup flags, from the
        // on-demand resolution above, or from the registry fallback)
        if (!video_ctx.is_ready()) {
            return make_error("No video diffusion model loaded. Start server with --diffusion-model pointing to a video model", 503);
        }

        // THE DEFAULT IS THE MODEL'S, NOT A CONSTANT. A hardcoded 16 here was a
        // guaranteed HTTP 500 for LTX-2.5, whose frame count must be 1 plus a
        // multiple of 8 -- omitting `frames` could not succeed. The per-type
        // recommendation already existed (16 AnimateDiff / 14 SVD / 25 LTX), it
        // just was not consulted, so nothing changes for the other models.
        const int default_frames = llama_video_diffusion_get_recommended_frames(
                llama_video_diffusion_get_params(video_ctx.ctx).type);

        int num_frames = json_value(body, "frames", default_frames);
        const int max_frames = video_max_frames_for(
                llama_video_diffusion_get_params(video_ctx.ctx).type);
        if (num_frames < MIN_FRAMES || num_frames > max_frames) {
            return make_error("'frames' must be between " + std::to_string(MIN_FRAMES) + " and " + std::to_string(max_frames), 400);
        }
        // ... and the model's own rule, which used to be enforced only inside
        // the generation and reported only to the server log. An unsatisfiable
        // frame count is the CALLER's to fix, so it is a 400 carrying the
        // explanation rather than a 500 carrying "Video generation failed".
        //
        // THE GRID RULE ONLY. This used to call check_frames_for_ctx, which
        // also costs the render's memory -- but at the MODEL'S DEFAULT step
        // count, because it runs here, before `steps` has been parsed. On Wan
        // 2.1 (default_steps = 30) that refused every over-budget frame count
        // at 30 steps whatever the caller sent: `frames=62, steps=10` needs
        // ~2.7 GiB and fits comfortably, and was refused in a sentence naming
        // "30 steps" -- a number the caller never sent, which is exactly the
        // class of dishonesty the refusal contract was written to prevent
        // (Phase 1 review F1). The capacity half now runs once, below, with
        // this request's own steps, size and cfg_scale.
        // ── `continue`: this clip continues the previous LTX-2.5 render ──────
        // The previous render's last overlap latents are still in the video
        // context; this request starts from them (see
        // llama_video_diffusion_set_continue). Validated here, by name,
        // before any model work: the film job chains shots with this.
        bool continue_prev = false;
        if (body.contains("continue")) {
            if (!body["continue"].is_boolean()) {
                return make_error("'continue' must be a boolean", 400);
            }
            continue_prev = body["continue"].get<bool>();
        }
        if (continue_prev) {
            const int carried = llama_video_diffusion_carry_frames(video_ctx.ctx);
            if (carried <= 0) {
                return make_error("'continue' was requested but this server holds no previous LTX-2.5 "
                                  "render to continue from (render a first clip on the loaded model, "
                                  "then continue it; a model reload clears it).", 409);
            }
            if (body.contains("image") && !json_value(body, "image", std::string()).empty()) {
                return make_error("'continue' cannot be combined with 'image': frame 0 is the previous "
                                  "clip's tail.", 400);
            }
            if (body.contains("keyframes")) {
                return make_error("'continue' cannot be combined with 'keyframes' in this build.", 400);
            }
            const int tc = llama_video_diffusion_temporal_compression_for_ctx(video_ctx.ctx);
            if (tc > 1 && (num_frames < tc || num_frames % tc != 0)) {
                return make_error("a continued clip adds whole latent frames of " + std::to_string(tc) +
                                  " pixel frames after the carried tail, so 'frames' must be a positive "
                                  "multiple of " + std::to_string(tc) + "; " + std::to_string(num_frames) +
                                  " is not. Try " + std::to_string(((num_frames + tc - 1) / tc) * tc) + ".", 400);
            }
        }
        if (!continue_prev) {
            char frames_err[512];
            if (!llama_video_diffusion_check_frame_grid_for_ctx(video_ctx.ctx, num_frames,
                                                                     frames_err, sizeof(frames_err))) {
                return make_error(frames_err, 400);
            }
        }

        int fps = json_value(body, "fps", 8);
        if (fps < 1 || fps > MAX_FPS) {
            return make_error("'fps' must be between 1 and " + std::to_string(MAX_FPS), 400);
        }

        // THE DEFAULT IS THE MODEL'S, NOT A CONSTANT -- the same fix, for the
        // same reason, that `frames` got a few lines above.
        //
        // A hardcoded "512x512" was harmless only for as long as `size` was
        // parsed and thrown away. The moment `size` became load-bearing for
        // image requests it turned into a guaranteed 400 for LTX-2.5, which
        // renders 768x512: omitting `size` on an img2vid request could not
        // succeed, so the feature was unreachable at its own defaults. Ask the
        // loaded context, exactly as `default_frames` does. Nothing changes for
        // a model that reports nothing (frame_size writes 0,0) or for text-only
        // requests, whose `size` is still discarded below.
        int default_w = 0, default_h = 0;
        llama_video_diffusion_frame_size(video_ctx.ctx, &default_w, &default_h);
        if (default_w <= 0 || default_h <= 0) { default_w = 512; default_h = 512; }
        const std::string default_size =
            std::to_string(default_w) + "x" + std::to_string(default_h);

        std::string size_str = json_value(body, "size", default_size);
        int width = default_w, height = default_h;
        if (!parse_size(size_str, width, height)) {
            return make_error("Invalid 'size' format, expected 'WxH' (e.g., '" + default_size + "')", 400);
        }

        // Validate dimensions (must be multiple of VIDEO_BLOCK_SIZE)
        // Note: These are validated for user feedback but actual output dimensions
        // depend on the loaded model configuration (set at server startup)
        if (width % VIDEO_BLOCK_SIZE != 0 || height % VIDEO_BLOCK_SIZE != 0) {
            return make_error("Width and height must be multiples of " + std::to_string(VIDEO_BLOCK_SIZE), 400);
        }
        if (continue_prev) {
            int cw = 0, ch = 0;
            if (llama_video_diffusion_carry_size(video_ctx.ctx, &cw, &ch) == 0 &&
                cw > 0 && ch > 0 && (width != cw || height != ch)) {
                return make_error(
                    "'size' " + size_str + " cannot be used by a continuation: the carried tail was "
                    "rendered at " + std::to_string(cw) + "x" + std::to_string(ch) + ", and ltx2_txt2vid "
                    "refuses a continued clip at a different geometry. Omit 'size' to continue at "
                    "the same size, or render a fresh clip first.", 400);
            }
        }

        // ---- the conditioning image (LTX-2.5 image-to-video) ---------------
        //
        // ADDITIVE ON /v1/videos/generations RATHER THAN GRAFTED ONTO
        // /v1/videos/from-image. That endpoint is the SVD/Wan path: it takes no
        // prompt, whitelists model to svd|svd-xt, carries motion_bucket_id
        // (meaningless for LTX), and calls the one-argument encode_mp4 -- so an
        // LTX render routed there would silently lose its audio track. Every
        // existing field here (prompt, frames, fps, seed, steps, the audio
        // handling, the muxer, the DB row) keeps working unchanged, which is
        // also what the reference does: t2v and i2v are one pipeline with one
        // extra argument.
        const std::string image_b64 = json_value(body, "image", std::string());
        const bool has_image = !image_b64.empty();

        struct llama_image cond_image = {};
        if (has_image) {
            std::string b64_data = image_b64;
            const size_t marker = b64_data.find("base64,");
            if (marker != std::string::npos) { b64_data = b64_data.substr(marker + 7); }
            std::vector<uint8_t> image_bytes;
            try {
                const std::string decoded = base64::decode(b64_data);
                image_bytes.assign(decoded.begin(), decoded.end());
            } catch (const std::exception &) {
                return make_error("'image' is not valid base64", 400);
            }
            // A CAP ON THE DECODED SIZE, ENFORCED BEFORE DECODING. A few kB of
            // PNG can decode to gigabytes -- the classic decompression bomb --
            // and the request body limit upstream cannot see that, because it
            // bounds the COMPRESSED bytes. The probe parses the header only, so
            // the refusal happens before stbi allocates w*h*channels (review
            // F6: the original cap fired only after the full decode had
            // already spiked memory). The image is downscaled to the render
            // size anyway, so nothing legitimate is refused.
            {
                int iw = 0, ih = 0;
                if (!llama_image_info_from_memory(
                        image_bytes.data(), image_bytes.size(), &iw, &ih)) {
                    return make_error("'image' could not be decoded as an image", 400);
                }
                if (iw > MAX_DIMENSION || ih > MAX_DIMENSION || iw < 1 || ih < 1) {
                    return make_error(
                        "'image' decodes to " + std::to_string(iw) + "x" +
                        std::to_string(ih) + "; each side must be between 1 and " +
                        std::to_string(MAX_DIMENSION) + ". It is resized to the render "
                        "size, so a larger source buys nothing.", 400);
                }
            }
            cond_image = llama_image_load_from_memory_channels(
                image_bytes.data(), image_bytes.size(), 3);
            if (cond_image.data == nullptr) {
                return make_error("'image' could not be decoded as an image", 400);
            }
            // Belt: the header probe and the decoder disagree only on a
            // malformed file; hold the decoded result to the same cap.
            if (cond_image.width  > MAX_DIMENSION || cond_image.height > MAX_DIMENSION ||
                cond_image.width  < 1             || cond_image.height < 1) {
                return make_error("'image' header and decoded dimensions disagree", 400);
            }
        }
        // EVERY path out of this handler below frees it, including the eight
        // early-return 4xx/5xx ones and the exception paths. A guard rather than
        // eight calls: one missed return is a leak of a full-resolution RGB
        // buffer per request, which is the kind of thing that only shows up
        // under load on a fleet host.
        struct cond_image_guard {
            struct llama_image * im;
            ~cond_image_guard() { if (im && im->data) { llama_image_free(im); } }
        } cond_image_owner { &cond_image };

        // FIT THE CONDITIONING FRAME TO THE RENDER GEOMETRY.
        //
        // LTX-2.5 stretches the conditioning frame to the render size with
        // no aspect correction. A still whose proportions differ from the
        // video canvas (the pipeline's old square checkpoints against the
        // native 768x512 render) was distorted before a single frame was
        // denoised. Centre-crop to the target aspect and resample instead,
        // so the composition survives the handoff even when the source
        // geometry is not exactly what the model renders.
        if (has_image &&
            llama_video_diffusion_get_params(video_ctx.ctx).type == LLAMA_VIDEO_LTX2 &&
            (cond_image.width != width || cond_image.height != height)) {
            struct llama_image fitted = fit_conditioning_image(cond_image, width, height);
            if (fitted.data == nullptr) {
                return make_error("failed to fit the conditioning image to the render size", 500);
            }
            llama_image_free(&cond_image);
            cond_image = fitted;
            SRV_INF("%s", "conditioning frame centre-cropped and resampled to the render size");
        }

        // ---- `size` --------------------------------------------------------
        //
        // TEXT-TO-VIDEO NOW HONORS `size` ON LTX-2.5, via a per-request override
        // staged on the context (see
        // llama_video_diffusion_set_frame_size_override) and cleared after
        // the render -- a staged value that outlived its request would silently
        // reframe every later request that did not name a size. The divisibility
        // and ceiling validation happens in the staging call itself, which can
        // see the loaded VAE's compression ratio.
        //
        // With an image the conditioning frame has a real aspect ratio that the
        // encoder resizes to, so a `size` that the model cannot honour would
        // silently reframe the user's picture. That is still refused, naming the
        // size that would work, which is the same treatment `frames` already
        // gets. Non-LTX-2.5 text-only requests keep the old discard: their
        // render paths read the model defaults and cannot take an override.
        if (has_image) {
            int mw = 0, mh = 0;
            llama_video_diffusion_frame_size(video_ctx.ctx, &mw, &mh);
            if (mw > 0 && mh > 0 && (width != mw || height != mh)) {
                return make_error(
                    "'size' " + size_str + " cannot be satisfied by the loaded model, which renders "
                    + std::to_string(mw) + "x" + std::to_string(mh) + ". With an 'image' present the "
                    "size is load-bearing -- the conditioning frame is resized to it -- so this is "
                    "refused rather than silently reframing your image. Use \"size\": \""
                    + std::to_string(mw) + "x" + std::to_string(mh) + "\".", 400);
            }
            // ── AND THE IMAGE'S OWN SIZE, ON THE NON-LTX-2.5 PATH ───────────
            //
            // LTX-2.5's entry point is handed `width`/`height` explicitly and
            // resizes the conditioning frame to them. `img2vid` is not: it
            // takes its render geometry FROM THE IMAGE
            // (`width = init_frame->width`), so an off-size upload would render
            // at the upload's size, quietly ignoring both the model's native
            // resolution and the `size` the request asked for. Refused, naming
            // the size that works, rather than serving a clip at a geometry
            // nobody chose.
            // Refused at ADMISSION with the reason, rather than letting the
            // render fail into an opaque 500.
            {
                char why[768];
                if (llama_video_diffusion_image_path_refused(video_ctx.ctx, why, sizeof(why))) {
                    return make_error(why, 400);
                }
            }
            if (llama_video_diffusion_get_params(video_ctx.ctx).type != LLAMA_VIDEO_LTX2 &&
                mw > 0 && mh > 0 &&
                (cond_image.width != mw || cond_image.height != mh)) {
                return make_error(
                    "the 'image' is " + std::to_string(cond_image.width) + "x" +
                    std::to_string(cond_image.height) + ", and this model's image-to-video path "
                    "renders at the conditioning frame's own size rather than resizing it. That "
                    "would render at a geometry neither you nor the model chose. Send the image "
                    "at " + std::to_string(mw) + "x" + std::to_string(mh) + ".", 400);
            }
        } else {
            (void)width;   // Dimensions are model-dependent at runtime
            (void)height;
        }

        std::string response_format = json_value(body, "response_format", std::string("b64_json"));
        if (response_format != "url" && response_format != "b64_json" && response_format != "frames") {
            return make_error("'response_format' must be 'url', 'b64_json', or 'frames'", 400);
        }

        // Video generation extensions
        int steps = json_value(body, "steps", 0);      // 0 = use model default
        float cfg_scale = json_value(body, "cfg_scale", 0.0f);  // 0 = use model default
        int64_t seed = json_value(body, "seed", (int64_t)-1);

        // TaylorSeer forecasting profile: off | quality | balanced | turbo
        enum ltx2_taylor_profile taylor_profile = ltx2_taylor_profile_from_env();
        if (body.contains("taylor_profile") && !body.at("taylor_profile").is_null()) {
            if (!body.at("taylor_profile").is_string()) {
                return make_error("'taylor_profile' must be a string ('off', 'quality', 'balanced', or 'turbo')", 400);
            }
            const std::string tp_str = body.at("taylor_profile").get<std::string>();
            if (!ltx2_taylor_profile_from_str(tp_str.c_str(), &taylor_profile)) {
                return make_error("invalid 'taylor_profile' '" + tp_str +
                                  "'; expected one of 'off', 'quality', 'balanced', 'turbo'", 400);
            }
        }

        // P2-5. 0 still means "use the model's default" on steps and cfg_scale.
        // Checked BEFORE the capacity check below, so an absurd step count gets
        // the specific message about steps rather than a memory-budget sentence
        // that would be technically true and useless.
        if (steps != 0 && (steps < MIN_STEPS || steps > MAX_STEPS)) {
            return make_error("'steps' must be between " + std::to_string(MIN_STEPS) + " and " +
                              std::to_string(MAX_STEPS) + " (or 0 to use the model's default)", 400);
        }
        if (cfg_scale != 0.0f && (cfg_scale < MIN_CFG_SCALE || cfg_scale > MAX_CFG_SCALE)) {
            return make_error("'cfg_scale' must be between " + std::to_string((int) MIN_CFG_SCALE) +
                              " and " + std::to_string((int) MAX_CFG_SCALE) +
                              " (or 0 to use the model's default)", 400);
        }
        if (seed < -1) {
            return make_error("'seed' must be -1 (random) or a non-negative integer", 400);
        }

        // ---- CAPACITY, WITH THIS REQUEST'S OWN NUMBERS ---------------------
        //
        // THE 400 THAT USED TO BE A CORE DUMP. The frame check above ran before
        // `steps`, `size` and `cfg_scale` were parsed, so it could only cost the
        // render at the model's defaults -- and for every non-LTX-2.5
        // architecture it could not cost it at all, because check_frames
        // returned true unconditionally for them. A 16-frame Wan request at
        // 832x480 x 25 steps therefore sailed through admission and met its
        // limit inside ggml_new_object, whose answer to an exhausted pool is
        // GGML_ASSERT -> abort(): no unwind, no ex_wrapper, no response, and
        // every other model and chat on the host dead with it.
        //
        // Checked HERE, second, because this is the first point at which all
        // four of the numbers that determine the working set are known. The
        // earlier check stays where it is so that a bad frame count still gets
        // the more specific message.
        //
        // THE RESOLUTION: the loaded context supplies its own for 0,0 -- which
        // is right for every request EXCEPT a text-only LTX-2.5 one that named a
        // `size`, because that render now honours the override (see the `size`
        // note above). Costing the pool against 768x512 while the render runs
        // 2048x1152 would under-count by 7x -- the same abort this check exists
        // to prevent. So when the request named a size the model does not
        // natively render AND the render path can honour it (text-only LTX-2.5,
        // no carry conflict), cost THIS request's width/height; costing an
        // img2vid request's size would over-count, because img2vid is refused
        // for a mismatch before it ever renders.
        // A carry+size conflict was already refused above, so reaching here with
        // `continue` means the sizes agree and the native cost is right.
        {
            const bool ltx2_t2v_named_size =
                !has_image &&
                llama_video_diffusion_get_params(video_ctx.ctx).type == LLAMA_VIDEO_LTX2 &&
                (width != default_w || height != default_h);
            char cap_err[512];
            if (!llama_video_diffusion_check_capacity_for_ctx(
                    video_ctx.ctx, num_frames,
                    ltx2_t2v_named_size ? width : 0,
                    ltx2_t2v_named_size ? height : 0, steps, cfg_scale,
                    cap_err, sizeof(cap_err))) {
                return make_error(cap_err, 400);
            }
        }

        // ---- LTX-2.5 prompt enhancement -----------------------------------
        //
        // THE DEFAULT IS ON WHENEVER AN ENHANCER IS CONFIGURED, and off
        // otherwise. Three reasons, in order of weight:
        //   1. It is the reference configuration. LTX-2.5's pipeline puts the
        //      enhancer ahead of the text encoder and the official ComfyUI
        //      template ships it enabled; a 3-word prompt is measurably
        //      off-distribution for this model (z-latent rms 0.85 against a
        //      1.08 reference).
        //   2. Configuring the model is already an explicit, deliberate act.
        //      A server started without --video-prompt-enhancer-model behaves
        //      byte for byte as it did before, so nothing changes under anyone.
        //   3. The rewrite is never silent: `revised_prompt` carries the
        //      caption that was actually generated from, and `prompt_enhanced`
        //      says whether it differs from what the caller sent.
        // A caller can force either way with "enhance_prompt": true|false.
        const bool enhance_default = this->params.video_prompt_enhancer_default
                                     && !this->params.video_prompt_enhancer_model.empty();
        const bool want_enhance    = json_value(body, "enhance_prompt", enhance_default);

        std::string caption          = prompt;   // what actually reaches the text encoder
        bool        prompt_enhanced  = false;
        std::string enhancer_status  = want_enhance ? "unavailable" : "disabled";
        int         enhanced_words   = 0;

        if (want_enhance) {
            if (struct common_prompt_enhancer * pe = get_prompt_enhancer()) {
                const auto r = common_prompt_enhance(pe, prompt);
                caption         = r.caption;
                prompt_enhanced = r.enhanced;
                enhanced_words  = r.words;
                switch (r.status) {
                    case COMMON_PROMPT_ENHANCER_OK:         enhancer_status = "ok";         break;
                    case COMMON_PROMPT_ENHANCER_CLAMPED:    enhancer_status = "clamped";    break;
                    case COMMON_PROMPT_ENHANCER_RESAMPLED:  enhancer_status = "resampled";  break;
                    // Accepted, but ABOVE the 220-word ceiling: no attempt
                    // landed in band and no sentence boundary allowed a clamp.
                    // Reported distinctly from "clamped" on purpose -- a client
                    // reading "clamped" is entitled to conclude the caption is
                    // in band, and this one is not.
                    case COMMON_PROMPT_ENHANCER_OVER_BAND:  enhancer_status = "over_band";  break;
                    case COMMON_PROMPT_ENHANCER_TOO_SHORT:  enhancer_status = "too_short";  break;
                    default:                                enhancer_status = "failed";     break;
                }
                LOG_INF("%s: prompt enhancer: %s, %d words, %d attempt(s)\n",
                        __func__, enhancer_status.c_str(), r.words, r.attempts);

                // THE DIVERGENCE SURFACES IN THE RESPONSE RATHER THAN HIDING.
                // The reference's i2v enhancement SEES the image: it resizes it
                // to a long side of 896 and passes it as an image content part
                // alongside an i2v-specific system prompt. Ours is text-only --
                // common_prompt_enhance takes no image and there is no mtmd
                // plumbing in that file -- so on an image request the caption
                // was written BLIND. Reporting plain "ok" here would be a silent
                // fallback: a caller reading "ok" is entitled to believe the
                // enhancer did what the reference does. It did not.
                //
                // This is reported, not refused, because a blind caption is
                // still better than a three-word prompt for this model (z-latent
                // rms 0.85 against a 1.08 reference) -- the caller just has to
                // be able to find out.
                if (has_image && enhancer_status == "ok") {
                    enhancer_status = "ok_text_only";
                }
            }
        }

        // Set up progress tracking - initialize values before callback registration
        video_ctx.current_frame.store(0);
        video_ctx.total_frames.store(num_frames);
        video_ctx.current_step.store(0);
        video_ctx.total_steps.store(steps > 0 ? steps : 25);

        // Set progress callback before marking as generating
        llama_video_diffusion_set_progress_callback(video_ctx.ctx, progress_callback, &video_ctx);

        // Atomically acquire the generation slot (prevents TOCTOU race)
        if (!video_ctx.try_start_generating()) {
            return make_error("Video generation already in progress", 503);
        }

        video_slot_guard slot_guard{ video_ctx.is_generating };
        // No second activity entry: `device`, claimed at handler entry, has held
        // the device since before the implicit load and holds it through the
        // render. Taking another here would be a second entry to strand.

        // Generate video
        json data = json::array();
        int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        // Persist generation to database
        std::string gen_id = "vid-" + random_string();
        {
            json gen_params = {
                {"frames", num_frames}, {"fps", fps}, {"steps", steps},
                {"cfg_scale", cfg_scale}, {"seed", seed},
                {"taylor_profile", ltx2_taylor_profile_name(taylor_profile)},
                // Recorded so a stored generation can be told apart from a t2v
                // one after the fact. The image bytes themselves are not stored.
                {"image_conditioned", has_image}
            };
            db_generation_create(this->db, gen_id, "video", model, created,
                                 prompt, negative_prompt, gen_params);
        }

        // What the render actually produced, captured before the video is freed
        // so the DB row and the response cannot disagree with each other or with
        // the artifact. Seeded from the request only so they are defined on a
        // path that never reaches the render.
        int rendered_frames = num_frames;
        int rendered_fps    = fps;

        {
            std::lock_guard<std::mutex> lock(video_ctx.mtx);

            // The whole-render backstop for the silent-corruption class. The
            // pipeline checks per segment; this also covers the encoder, the
            // connectors, the VAE decode and the audio chain, i.e. everything
            // outside the segment loop. See llama-gpu-reset.h.
            struct llama_gpu_reset_window reset_w;
            llama_gpu_reset_window_open(&reset_w);

            // ── AN IMAGE DOES NOT MEAN LTX-2.5 (review finding F3) ──────────
            //
            // This dispatched every `image` request to the LTX-2.5 entry point,
            // whichever model was loaded. Combined with /v1/videos/from-image
            // whitelisting `model` to svd|svd-xt, that left WAN IMG2VID
            // UNREACHABLE THROUGH THE SERVER: one endpoint sent it to LTX-2.5's
            // function and the other refused it by name, so the library path
            // had no way in.
            //
            // Dispatched on the loaded architecture instead. LTX-2.5 keeps the
            // exact call it had -- same function, same arguments, same order --
            // so the shipped and user-validated image path does not move.
            // ── LTX-2.5 keyframes: [{"image": <b64>, "frame": N | "last"}] ──
            // Parsed and staged BEFORE generation, cleared after; every parse
            // failure is a named 400, never a silent drop (house rule).
            std::vector<struct llama_image> kf_imgs;
            std::vector<int> kf_frames_v;
            bool kf_staged = false;
            json keyframe_positions = json::array();
            if (body.contains("keyframes")) {
                // The mutual exclusion is enforced HERE, immediately and by
                // name -- the pipeline-level refusal below it was reached only
                // after ~30 s of model work and surfaced as a generic 500
                // (external contract test, 2026-09-03). It remains as defense
                // in depth; this is the contract's answer.
                if (body.contains("image") && !json_value(body, "image", std::string()).empty()) {
                    return make_error("'keyframes' cannot be combined with 'image': put the "
                                      "start frame in the keyframes list as {\"frame\": 0} "
                                      "instead.", 400);
                }
                // The ceiling is the library's, not a second copy of it: these two
                // numbers had to agree and nothing said so.
                if (!body["keyframes"].is_array() || body["keyframes"].empty() ||
                    body["keyframes"].size() > (size_t) LLAMA_LTX2_MAX_KEYFRAMES) {
                    return make_error(
                        "'keyframes' must be an array of 1.." +
                            std::to_string(LLAMA_LTX2_MAX_KEYFRAMES) +
                            " {image, frame} objects",
                        400);
                }
                std::vector<ltx2_timeline_point> timeline;
                for (const auto & kf : body["keyframes"]) {
                    if (!kf.is_object() || !kf.contains("image") || !kf["image"].is_string() ||
                        kf["image"].get<std::string>().empty())
                        return make_error("each keyframe needs a base64 image", 400);
                    if (kf.contains("frame") == kf.contains("time_seconds"))
                        return make_error("each keyframe needs exactly one of frame or time_seconds", 400);
                    ltx2_timeline_point point;
                    if (kf.contains("time_seconds")) {
                        if (!kf["time_seconds"].is_number()) return make_error("time_seconds must be numeric", 400);
                        point.requested_seconds = kf["time_seconds"].get<double>();
                    } else if (kf["frame"].is_string() && kf["frame"] == "last") {
                        point.requested_frame = num_frames - 1;
                    } else if (kf["frame"].is_number_integer()) {
                        const double frame = kf["frame"].get<double>();
                        if (frame < 0 || frame >= num_frames) return make_error("keyframe is outside clip", 400);
                        point.requested_frame = static_cast<int>(frame);
                    } else {
                        return make_error("frame must be an integer or last", 400);
                    }
                    timeline.push_back(point);
                }
                const int compression = llama_video_diffusion_temporal_compression_for_ctx(video_ctx.ctx);
                if (compression <= 0) return make_error("model temporal compression is unavailable", 400);
                const auto resolved = ltx2_validate_timeline(timeline, num_frames, fps, compression);
                if (!resolved.ok) return make_error("keyframes are invalid: " + resolved.error, 400);
                for (size_t index = 0; index < resolved.points.size(); ++index) {
                    const auto & point = resolved.points[index];
                    json receipt = {{"index", index}, {"resolved_frame", point.resolved_frame},
                                    {"latent_frame", point.latent_frame}, {"effective_frame", point.effective_frame},
                                    {"effective_time_seconds", point.effective_frame / static_cast<double>(fps)},
                                    {"temporal_compression", compression},
                                    {"conditioning_mode", point.latent_frame == 0 ? "pinned_start" : "appended_keyframe"}};
                    if (body["keyframes"][index].contains("frame"))
                        receipt["requested_frame"] = body["keyframes"][index]["frame"];
                    else
                        receipt["requested_time_seconds"] = point.requested_seconds;
                    keyframe_positions.push_back(std::move(receipt));
                }
                // Validate every position before decoding any potentially large image.
                for (size_t i = 0; i < resolved.points.size(); ++i) {
                    std::string raw;
                    try {
                        raw = base64::decode(body["keyframes"][i]["image"].get<std::string>());
                    } catch (const std::exception &) {
                        for (auto & image : kf_imgs) llama_image_free(&image);
                        return make_error("keyframe image is not valid base64", 400);
                    }
                    int width = 0, height = 0;
                    const auto * bytes = reinterpret_cast<const unsigned char *>(raw.data());
                    if (!llama_image_info_from_memory(bytes, raw.size(), &width, &height) ||
                        width <= 0 || height <= 0 || static_cast<int64_t>(width) * height > 16777216) {
                        for (auto & image : kf_imgs) llama_image_free(&image);
                        return make_error("keyframe image exceeds limits or has invalid header", 400);
                    }
                    auto image = llama_image_load_from_memory_channels(bytes, raw.size(), 3);
                    if (!image.data) {
                        for (auto & previous : kf_imgs) llama_image_free(&previous);
                        return make_error("a keyframe image failed to decode", 400);
                    }
                    kf_imgs.push_back(image);
                    kf_frames_v.push_back(resolved.points[i].resolved_frame);
                }
                if (llama_video_diffusion_set_keyframes(video_ctx.ctx, kf_imgs.data(),
                                                             kf_frames_v.data(), (int) kf_imgs.size()) != 0) {
                    for (auto & q : kf_imgs) llama_image_free(&q);
                    return make_error("keyframes were refused -- see the server log for the "
                                      "reason (LTX-2.5 only; not combinable with 'image'; at "
                                      "most " + std::to_string(LLAMA_LTX2_MAX_KEYFRAMES) +
                                      ")", 400);
                }
                kf_staged = true;
                for (auto & q : kf_imgs) llama_image_free(&q);
            }

            // ── MSR references: ["<b64>", ...] ─────────────────────────────
            //
            // SUBJECTS, NOT FRAMES, which is why this is its own field and not
            // a keyframe with a null position. A reference says "this character
            // looks like this"; a keyframe says "the clip passes through this
            // picture at second 3". They combine freely.
            std::vector<struct llama_image> ref_imgs;
            bool ref_staged = false;
            if (body.contains("references")) {
                if (!body["references"].is_array() || body["references"].empty() ||
                    body["references"].size() > (size_t) LLAMA_LTX2_MAX_REFERENCES) {
                    return make_error(
                        "'references' must be an array of 1.." +
                            std::to_string(LLAMA_LTX2_MAX_REFERENCES) +
                            " base64 images",
                        400);
                }
                if (!llama_video_diffusion_references_supported(video_ctx.ctx)) {
                    return make_error("this video model carries no MSR reference adapter, so it "
                                      "has no way to read reference images. Load the model with "
                                      "the reference adapter merged.", 400);
                }
                for (const auto & r : body["references"]) {
                    if (!r.is_string() || r.get<std::string>().empty()) {
                        for (auto & q : ref_imgs) llama_image_free(&q);
                        return make_error("each reference must be a non-empty base64 image", 400);
                    }
                    // Same decode and the same limits as a keyframe image: a
                    // reference is an ordinary picture, it just answers a
                    // different question.
                    std::string raw;
                    try {
                        raw = base64::decode(r.get<std::string>());
                    } catch (const std::exception &) {
                        for (auto & q : ref_imgs) llama_image_free(&q);
                        return make_error("reference image is not valid base64", 400);
                    }
                    int rw = 0, rh = 0;
                    const auto * bytes = reinterpret_cast<const unsigned char *>(raw.data());
                    if (!llama_image_info_from_memory(bytes, raw.size(), &rw, &rh) ||
                        rw <= 0 || rh <= 0 || static_cast<int64_t>(rw) * rh > 16777216) {
                        for (auto & q : ref_imgs) llama_image_free(&q);
                        return make_error("reference image exceeds limits or has invalid header", 400);
                    }
                    auto image = llama_image_load_from_memory_channels(bytes, raw.size(), 3);
                    if (!image.data) {
                        for (auto & q : ref_imgs) llama_image_free(&q);
                        return make_error("a reference image failed to decode", 400);
                    }
                    ref_imgs.push_back(image);
                }
                const int rc = llama_video_diffusion_set_references(
                    video_ctx.ctx, ref_imgs.data(), (int) ref_imgs.size());
                for (auto & q : ref_imgs) llama_image_free(&q);
                if (rc != 0) {
                    return make_error(rc == -2
                        ? "this video model carries no MSR reference adapter"
                        : "references were refused -- see the server log for the reason", 400);
                }
                ref_staged = true;
            }

            const bool ltx2_loaded =
                llama_video_diffusion_get_params(video_ctx.ctx).type == LLAMA_VIDEO_LTX2;
            // THE PER-REQUEST SIZE OVERRIDE, staged for a text-only LTX-2.5
            // render that named `size`. Cleared unconditionally below, for the
            // same reason keyframes and references are: staging persists on the
            // context, so a value that outlived its request would silently
            // reframe the next request that did not name a size. The staging
            // call validates divisibility and the 4096 ceiling against the
            // loaded VAE, refusing here with the name of a size that works.
            bool size_staged = false;
            if (!has_image && ltx2_loaded) {
                int native_w = 0, native_h = 0;
                llama_video_diffusion_frame_size(video_ctx.ctx, &native_w, &native_h);
                // A request that names the model's own size (or omits `size`,
                // which defaults to it) stages nothing -- the render reads the
                // load-time geometry either way.
                if (native_w > 0 && native_h > 0 && (width != native_w || height != native_h)) {
                    const int rc = llama_video_diffusion_set_frame_size_override(
                        video_ctx.ctx, width, height);
                    if (rc != 0) {
                        int mw = 0, mh = 0;
                        llama_video_diffusion_frame_size(video_ctx.ctx, &mw, &mh);
                        return make_error(
                            "'size' " + size_str + " cannot be honoured by the loaded model: the LTX-2.5 "
                            "VAE needs each side to be a positive multiple of its spatial compression and "
                            "at most 4096" + (mw > 0 ? ("; the model renders " + std::to_string(mw) + "x" +
                            std::to_string(mh) + " by default") : "") + ".", 400);
                    }
                    size_staged = true;
                }
            }
            struct size_override_guard {
                struct llama_video_ctx * ctx;
                bool armed = false;
                ~size_override_guard() {
                    if (armed) { llama_video_diffusion_set_frame_size_override(ctx, 0, 0); }
                }
            } size_override_owner {};
            if (size_staged) {
                size_override_owner.ctx   = video_ctx.ctx;
                size_override_owner.armed = true;
            }
            const int carried_frames = continue_prev ? llama_video_diffusion_carry_frames(video_ctx.ctx) : 0;
            if (continue_prev && llama_video_diffusion_set_continue(video_ctx.ctx, 1) != 0) {
                video_ctx.is_generating.store(false);
                return make_error("'continue' was requested but the previous render's tail is gone "
                                  "(the model was reloaded); render a first clip again.", 409);
            }
            const int prev_taylor_profile = llama_video_diffusion_get_taylor_profile(video_ctx.ctx);
            llama_video_diffusion_set_taylor_profile(video_ctx.ctx, (int) taylor_profile);
            struct taylor_profile_guard {
                struct llama_video_ctx * ctx;
                int prev;
                ~taylor_profile_guard() { llama_video_diffusion_set_taylor_profile(ctx, prev); }
            } taylor_guard{ video_ctx.ctx, prev_taylor_profile };

            struct llama_video * video =
                (has_image && ltx2_loaded)

                ? llama_video_diffusion_ltx2_img2vid(
                      video_ctx.ctx,
                      caption.c_str(),
                      cond_image.data,
                      cond_image.width,
                      cond_image.height,
                      num_frames,
                      steps,
                      cfg_scale,
                      negative_prompt.empty() ? nullptr : negative_prompt.c_str(),
                      seed)
                : has_image
                ? llama_video_diffusion_img2vid_prompted(
                      video_ctx.ctx, &cond_image,
                      caption.c_str(),
                      negative_prompt.empty() ? nullptr : negative_prompt.c_str(),
                      num_frames, steps, cfg_scale,
                      // The request's `strength`, defaulting to 0.7: enough of
                      // the schedule to follow the prompt, little enough that
                      // the conditioning frame is still visibly the same scene.
                      json_value(body, "strength", 0.7f),
                      seed)
                : llama_video_diffusion_txt2vid(
                      video_ctx.ctx,
                      caption.c_str(),
                      negative_prompt.empty() ? nullptr : negative_prompt.c_str(),
                      num_frames,
                      steps,
                      cfg_scale,
                      seed);
            if (kf_staged) {
                llama_video_diffusion_set_keyframes(video_ctx.ctx, nullptr, nullptr, 0);
            }
            if (ref_staged) {
                // Cleared for the same reason keyframes are: staging persists
                // on the context, so a later request that named none would
                // silently inherit these.
                llama_video_diffusion_set_references(video_ctx.ctx, nullptr, 0);
            }

            {
                uint64_t n_rst = 0;
                char why[1024];
                if (llama_gpu_reset_window_tripped(&reset_w, &n_rst, why, sizeof(why))) {
                    if (video) {
                        llama_video_diffusion_free_video(video);
                    }
                    video_ctx.is_generating.store(false);
                    LOG_ERR("post_videos_generations: %s\n", why);
                    db_generation_fail(this->db, gen_id, why);
                    return make_error(why, 500);
                }
            }

            if (video == nullptr || video->frames == nullptr) {
                video_ctx.is_generating.store(false);
                db_generation_fail(this->db, gen_id, "Video generation failed");
                return make_error("Video generation failed", 500);
            }

            json video_obj;
            if (!keyframe_positions.empty()) video_obj["keyframe_positions"] = keyframe_positions;
            if (continue_prev) {
                video_obj["continued"]      = true;
                video_obj["carried_frames"] = carried_frames;
            }

            // Whether the container this request returns ends up carrying the
            // soundtrack. Set ONLY by encode_mp4, from the writer's own state.
            // The `frames` path never touches it, so it stays false there --
            // which is correct: a PNG array is not a container.
            bool audio_in_container = false;

            if (response_format == "frames") {
                // Return individual frames as base64 PNGs
                json frames_arr = json::array();
                for (int i = 0; i < video->num_frames; i++) {
                    std::string frame_b64 = encode_frame_base64(&video->frames[i]);
                    if (frame_b64.empty()) {
                        llama_video_diffusion_free_video(video);
                        video_ctx.is_generating.store(false);
                        db_generation_fail(this->db, gen_id, "Failed to encode frame");
                        return make_error("Failed to encode frame " + std::to_string(i), 500);
                    }
                    frames_arr.push_back(frame_b64);
                }
                video_obj["frames"] = frames_arr;
                video_obj["fps"] = video->fps > 0 ? video->fps : fps;
            } else {
                // Try to encode as MP4, muxing the soundtrack if there is one.
                std::vector<uint8_t> mp4_data = encode_mp4(video, video_ctx.ctx, &audio_in_container);

                if (!mp4_data.empty()) {
                    // ── KEEP IT, so it can be opened again ──────────────────
                    //
                    // Before this the clip existed only in the response body:
                    // the browser that rendered it held the bytes and nothing
                    // else did, so the gallery on any other machine showed a
                    // record with nothing to play. Failure here is not fatal --
                    // the caller still gets its clip; only the second viewing
                    // is lost, and the log says so once.
                    if (video_artifacts && !video_artifacts->save(gen_id, mp4_data)) {
                        LOG_WRN("post_videos_generations: could not retain '%s'; the clip will "
                                "only exist in this response\n", gen_id.c_str());
                    }
                    // Successfully encoded to MP4
                    if (response_format == "b64_json") {
                        video_obj["b64_json"] = base64::encode(
                            reinterpret_cast<const char *>(mp4_data.data()), mp4_data.size());
                        video_obj["format"] = "mp4";
                    } else {
                        // URL format - save to temp file
                        std::string filename = "video_" + std::to_string(created) + ".mp4";
                        std::string filepath = std::string(TEMP_DIR) + filename;

                        FILE * fp = fopen(filepath.c_str(), "wb");
                        if (fp) {
                            fwrite(mp4_data.data(), 1, mp4_data.size(), fp);
                            fclose(fp);
                            video_obj["url"] = "file://" + filepath;
                            video_obj["format"] = "mp4";
                        } else {
                            LOG_WRN("post_videos_generations: failed to write video to '%s', falling back to base64\n", filepath.c_str());
                            video_obj["url"] = "data:video/mp4;base64," + base64::encode(
                                reinterpret_cast<const char *>(mp4_data.data()), mp4_data.size());
                            video_obj["format"] = "mp4";
                        }
                    }
                } else {
                    // FFmpeg not available - return frames as fallback
                    LOG_WRN("server_video: MP4 encoding not available, returning individual frames\n");
                    json frames_arr = json::array();
                    for (int i = 0; i < video->num_frames; i++) {
                        std::string frame_b64 = encode_frame_base64(&video->frames[i]);
                        if (!frame_b64.empty()) {
                            frames_arr.push_back(frame_b64);
                        }
                    }
                    video_obj["frames"] = frames_arr;
                    video_obj["fps"] = video->fps > 0 ? video->fps : fps;
                    video_obj["format"] = "frames";
                }
            }

            // AUDIO (Task 9 step 3). LTX-2.5 generates a soundtrack alongside
            // the frames; every other video architecture here produces none.
            //
            // The field is ABSENT, not empty, when there is no audio -- an
            // existing client parsing an existing model's response sees exactly
            // what it saw before. `take` hands the track over and clears it on
            // the context, so a failed generation cannot leave a previous
            // request's audio behind to be served with the next video.
            //
            // The rate is whatever the decoder produced and reported; the
            // server never names a sample rate of its own (see the assertion in
            // ltx2_audio_decode, which refuses to LABEL a buffer 48 kHz unless
            // the extender actually produced 48 kHz worth of samples).
            //
            // Emitted for every response_format, mp4 included: it is the
            // full-fidelity 16-bit PCM of the same track, where the container's
            // copy is lossy AAC, and it is the only way to reach the audio at
            // all on a `frames` response or a build without an AAC encoder.
            {
                int audio_rate = 0;
                char * audio_b64 =
                    llama_video_diffusion_take_audio_wav_base64(video_ctx.ctx, &audio_rate);
                if (audio_b64 != nullptr && audio_rate > 0) {
                    video_obj["audio"] = std::string(audio_b64);
                    video_obj["audio_format"] = "wav";
                    video_obj["audio_sample_rate"] = audio_rate;
                    // IS THE TRACK IN THE CONTAINER? Say so, do not let the
                    // client find out by listening.
                    //
                    // DERIVED, not asserted. `audio_in_container` is whatever
                    // the writer reported through encode_mp4 -- true only when
                    // an audio stream was actually created and the whole
                    // container was written and read back. It is false for
                    // `response_format=frames` (no container at all), false
                    // when the mp4 encode fell back to frames, and false on a
                    // build whose FFmpeg has no AAC encoder. A client that
                    // sees false still has the full-fidelity track in `audio`
                    // and knows it must play it alongside.
                    video_obj["audio_in_container"] = audio_in_container;
                }
                free(audio_b64);
            }

            // ---- WHAT WAS ACTUALLY RENDERED ---------------------------------
            //
            // P1-4. `size` is parsed, validated and then DISCARDED on a
            // text-only request -- the legacy txt2vid path reads
            // ctx->params.width/height and ignores it. That silence is what let
            // the UI print "512x512" under a clip that is 832x480: it had
            // nothing to report but the number it sent, so it reported that.
            //
            // These three fields come off the RETURNED VIDEO, not off the
            // request and not off the context. A client that renders them
            // cannot assert a geometry the artifact does not have, whatever it
            // asked for.
            rendered_frames = video->num_frames;
            rendered_fps    = video->fps > 0 ? video->fps : fps;

            video_obj["size"]   = std::to_string(video->width) + "x" + std::to_string(video->height);
            video_obj["frames_rendered"] = rendered_frames;
            video_obj["fps"]    = rendered_fps;

            // AND WHETHER THAT IS WHAT WAS ASKED FOR. Emitted only when the two
            // differ, so a client is told exactly once, in the case that
            // matters, rather than being handed a field it learns to ignore.
            // With an `image` present the sizes cannot differ -- that request is
            // refused above rather than silently reframed -- so this is the
            // text-only case by construction.
            if (video->width != width || video->height != height) {
                video_obj["requested_size"] = size_str;
                video_obj["size_honored"]   = false;
                video_obj["size_note"] =
                    "'size' was " + size_str + " but this model renders at a resolution fixed when "
                    "it was loaded, so the request's size was not used. The clip above is " +
                    std::to_string(video->width) + "x" + std::to_string(video->height) + ".";
            } else {
                video_obj["size_honored"] = true;
            }

            // `revised_prompt` is the caption the text encoder ACTUALLY saw --
            // the enhanced one when enhancement ran, the caller's own string
            // otherwise. It used to echo the input unconditionally. The two
            // fields beside it say which case this is and why, so a client can
            // tell "your prompt was used verbatim" from "your prompt was
            // expanded" without diffing strings.
            video_obj["revised_prompt"]         = caption;
            video_obj["prompt_enhanced"]        = prompt_enhanced;
            video_obj["prompt_enhancer_status"] = enhancer_status;
            // A SEPARATE FIELD, BECAUSE `ok_text_only` CAN ONLY REPLACE "ok".
            // An enhanced caption that was also clamped, resampled or over band
            // reports THAT status, and the fact that it was written without
            // seeing the image would vanish -- exactly the silent divergence
            // ok_text_only exists to prevent, surviving in three of the five
            // success paths. This field is true whenever an image request went
            // through the text-only enhancer, whatever else happened to it.
            //
            // Emitted only on image requests that actually ran the enhancer:
            // on a text-only request the question is meaningless, and a field
            // that is always present and always false teaches clients to ignore
            // it.
            if (has_image && enhancer_status != "disabled" &&
                enhancer_status != "unavailable") {
                video_obj["prompt_enhancer_saw_image"] = false;
            }
            if (prompt_enhanced) {
                video_obj["prompt_enhanced_words"] = enhanced_words;
            }
            // THE MODEL THAT RAN, not the model that was asked for. `model`
            // here is the request's string, which DEFAULTS to "animatediff" --
            // so a genuine LTX-2.5 render came back labelled "animatediff",
            // contradicting its own audio track, frame count and server log.
            // The loaded path is set by the loader and cannot disagree with
            // what generated these frames.
            video_obj["model"] = server_response_model_id(video_ctx.get_model_path(), model);
            video_obj["taylor_profile"] = ltx2_taylor_profile_name(taylor_profile);
            {
                int tt_n = 0, tt_comp = 0, tt_ext = 0;
                float tt_sp = 1.0f;
                llama_video_diffusion_get_last_taylor_telemetry(
                    video_ctx.ctx, &tt_n, &tt_comp, &tt_ext, &tt_sp);
                video_obj["taylor_telemetry"] = json{
                    {"n_steps",               tt_n},
                    {"steps_computed",        tt_comp},
                    {"steps_extrapolated",    tt_ext},
                    {"effective_speedup_est", tt_sp},
                };
            }
            // The descriptor the gallery validates before fetching. Published
            // only when the bytes are really on disk, so a client can tell
            // "retained" from "this render happened once".
            if (video_artifacts) {
                const int64_t retained = video_artifacts->bytes(gen_id);
                if (retained > 0) {
                    video_obj["artifact"] = json{
                        {"url",   server_video_artifacts::url(gen_id)},
                        {"mime",  "video/mp4"},
                        {"bytes", retained},
                    };
                }
            }
            data.push_back(video_obj);

            llama_video_diffusion_free_video(video);
        }

        video_ctx.is_generating.store(false);

        // Persist completion
        {
            int64_t completed_at = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            // The RENDERED counts, not the requested ones. /v1/videos/history is
            // the Library's source of truth; a row that records what was asked
            // for rather than what came back reintroduces, in the durable store,
            // exactly the lie P0-2 removed from the volatile one.
            db_generation_complete(this->db, gen_id, completed_at,
                                   "", "", 0, "mp4", rendered_frames, rendered_fps);
        }

        // Build response
        json response = {
            {"created", created},
            {"data", data}
        };
        // What this render had to do to the device before it could start, when
        // there was anything to say. Absent otherwise, so a client that never
        // reads it sees the response shape it always saw.
        if (!device_note.empty()) response["device_note"] = device_note;

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/videos/from-image
    //
    // Image-to-video generation endpoint (SVD style)
    //
    // Request body:
    // {
    //   "image": "<base64 encoded image>",
    //   "model": "svd|svd-xt",         // video model (default: svd)
    //   "frames": 14,                  // number of frames to generate
    //   "fps": 6,                      // frames per second
    //   "motion_bucket_id": 127,       // SVD motion intensity (1-255)
    //   "response_format": "url|b64_json|frames",
    //   "steps": 25,                   // optional
    //   "cfg_scale": 3.0,              // optional
    //   "seed": -1                     // optional
    // }
    //
    this->post_videos_from_image = [this](const server_http_req & req) -> server_http_res_ptr {
        // See post_videos_generations: claimed first, checked second, for the
        // whole handler. This route does not load implicitly (it requires a
        // resident model), but it takes the same shape so the two cannot drift.
        //
        // Same cost note, and for the same reason it is spelled out there: the
        // claim spans the base64 decode of the init image, which is bounded only
        // by the request body, and `is_ready()` takes `video_ctx.mtx`, which a
        // running render holds for its whole duration. A rejected request can
        // therefore hold the claim for a long time. Not a registry lookup.
        video_activity_guard device{ "a video render from an image" };
        if (auto busy = video_claim_then_check(device)) { return busy; }

        // Check if video model is loaded
        if (!video_ctx.is_ready()) {
            return make_error("No video diffusion model loaded. Start server with --diffusion-model pointing to a video model (SVD)", 503);
        }

        // Fast-path check - actual atomic acquisition happens after validation
        if (video_ctx.is_generating.load()) {
            return make_error("Video generation already in progress", 503);
        }

        // Parse request body
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            return make_error(std::string("Invalid JSON: ") + e.what(), 400);
        }

        // Extract parameters
        std::string image_b64 = json_value(body, "image", std::string());
        if (image_b64.empty()) {
            return make_error("'image' is required (base64 encoded)", 400);
        }

        // Model selection for img2vid (SVD variants)
        std::string model = json_value(body, "model", std::string("svd"));
        device.rename(video_latch_phrase("a video render from an image", model));
        if (model != "svd" && model != "svd-xt") {
            return make_error("'model' must be one of: svd, svd-xt", 400);
        }

        // Same rule as /v1/videos/generations: the default comes from the model
        // that is loaded (14 for SVD, which is what the hardcoded constant here
        // used to be), and an unsatisfiable count is a 400 with the reason.
        const int default_frames = llama_video_diffusion_get_recommended_frames(
                llama_video_diffusion_get_params(video_ctx.ctx).type);

        int num_frames = json_value(body, "frames", default_frames);
        if (num_frames < MIN_FRAMES || num_frames > MAX_FRAMES_PER_REQUEST) {
            return make_error("'frames' must be between " + std::to_string(MIN_FRAMES) + " and " + std::to_string(MAX_FRAMES_PER_REQUEST), 400);
        }
        // Grid rule only; see the same note on the generations handler. The
        // capacity half runs below, once the upload's real dimensions and this
        // request's steps/cfg_scale are known (Phase 1 review F1).
        {
            char frames_err[512];
            if (!llama_video_diffusion_check_frame_grid_for_ctx(video_ctx.ctx, num_frames,
                                                                     frames_err, sizeof(frames_err))) {
                return make_error(frames_err, 400);
            }
        }

        int fps = json_value(body, "fps", 6);
        if (fps < 1 || fps > MAX_FPS) {
            return make_error("'fps' must be between 1 and " + std::to_string(MAX_FPS), 400);
        }

        std::string response_format = json_value(body, "response_format", std::string("b64_json"));
        if (response_format != "url" && response_format != "b64_json" && response_format != "frames") {
            return make_error("'response_format' must be 'url', 'b64_json', or 'frames'", 400);
        }

        // SVD-specific parameter
        int motion_bucket_id = json_value(body, "motion_bucket_id", 127);
        if (motion_bucket_id < 1 || motion_bucket_id > 255) {
            return make_error("'motion_bucket_id' must be between 1 and 255", 400);
        }

        int steps = json_value(body, "steps", 0);
        float cfg_scale = json_value(body, "cfg_scale", 0.0f);
        int64_t seed = json_value(body, "seed", (int64_t)-1);

        // Decode input image
        std::vector<uint8_t> image_bytes;
        try {
            // Handle data URL format
            std::string b64_data = image_b64;
            if (b64_data.find("base64,") != std::string::npos) {
                b64_data = b64_data.substr(b64_data.find("base64,") + 7);
            }
            std::string decoded = base64::decode(b64_data);
            image_bytes.assign(decoded.begin(), decoded.end());
        } catch (const std::exception & e) {
            return make_error("Failed to decode image base64", 400);
        }

        struct llama_image init_image = llama_image_load_from_memory_channels(
            image_bytes.data(), image_bytes.size(), 3);
        if (init_image.data == nullptr) {
            return make_error("Failed to decode input image", 400);
        }

        // ---- CAPACITY, AT THE SIZE THIS PATH ACTUALLY RENDERS --------------
        //
        // The same admission check the txt2vid handler does, and it has to be
        // here rather than beside the frame check above because THIS path's
        // render resolution is the uploaded image's own -- img2vid reads
        // init_frame->width/height, not the context's. A large upload times a
        // large frame count is the same unbounded pool, and the same abort.
        {
            char cap_err[512];
            if (!llama_video_diffusion_check_capacity_for_ctx(
                    video_ctx.ctx, num_frames, init_image.width, init_image.height,
                    steps, cfg_scale, cap_err, sizeof(cap_err))) {
                llama_image_free(&init_image);
                return make_error(cap_err, 400);
            }
        }

        // Set up progress tracking
        video_ctx.current_frame.store(0);
        video_ctx.total_frames.store(num_frames);
        video_ctx.current_step.store(0);
        video_ctx.total_steps.store(steps > 0 ? steps : 25);

        llama_video_diffusion_set_progress_callback(video_ctx.ctx, progress_callback, &video_ctx);

        // Atomically acquire the generation slot (prevents TOCTOU race)
        if (!video_ctx.try_start_generating()) {
            llama_image_free(&init_image);
            return make_error("Video generation already in progress", 503);
        }
        video_slot_guard slot_guard{ video_ctx.is_generating };
        // No second activity entry: `device` has held it since handler entry.

        // Generate video
        json data = json::array();
        int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        // Persist generation to database
        enum ltx2_taylor_profile taylor_profile = ltx2_taylor_profile_from_env();
        if (body.contains("taylor_profile") && !body.at("taylor_profile").is_null()) {
            if (!body.at("taylor_profile").is_string()) {
                llama_image_free(&init_image);
                return make_error("'taylor_profile' must be a string ('off', 'quality', 'balanced', or 'turbo')", 400);
            }
            const std::string tp_str = body.at("taylor_profile").get<std::string>();
            if (!ltx2_taylor_profile_from_str(tp_str.c_str(), &taylor_profile)) {
                llama_image_free(&init_image);
                return make_error("invalid 'taylor_profile' '" + tp_str +
                                  "'; expected one of 'off', 'quality', 'balanced', 'turbo'", 400);
            }
        }
        std::string i2v_gen_id = "vid-" + random_string();
        {
            json gen_params = {
                {"type", "img2vid"}, {"frames", num_frames}, {"fps", fps},
                {"steps", steps}, {"cfg_scale", cfg_scale}, {"seed", seed},
                {"taylor_profile", ltx2_taylor_profile_name(taylor_profile)},
                {"motion_bucket_id", motion_bucket_id}
            };
            db_generation_create(this->db, i2v_gen_id, "video", model, created,
                                 "", "", gen_params);
        }

        {
            std::lock_guard<std::mutex> lock(video_ctx.mtx);

            const int prev_taylor_profile = llama_video_diffusion_get_taylor_profile(video_ctx.ctx);
            llama_video_diffusion_set_taylor_profile(video_ctx.ctx, (int) taylor_profile);
            struct taylor_profile_guard {
                struct llama_video_ctx * ctx;
                int prev;
                ~taylor_profile_guard() { llama_video_diffusion_set_taylor_profile(ctx, prev); }
            } taylor_guard{ video_ctx.ctx, prev_taylor_profile };

            struct llama_video * video = llama_video_diffusion_img2vid(
                video_ctx.ctx,
                &init_image,
                num_frames,
                steps,
                cfg_scale,
                seed
            );

            llama_image_free(&init_image);

            if (video == nullptr || video->frames == nullptr) {
                video_ctx.is_generating.store(false);
                db_generation_fail(this->db, i2v_gen_id, "Image-to-video generation failed");
                return make_error("Image-to-video generation failed", 500);
            }

            json video_obj;

            if (response_format == "frames") {
                json frames_arr = json::array();
                for (int i = 0; i < video->num_frames; i++) {
                    std::string frame_b64 = encode_frame_base64(&video->frames[i]);
                    if (frame_b64.empty()) {
                        llama_video_diffusion_free_video(video);
                        video_ctx.is_generating.store(false);
                        db_generation_fail(this->db, i2v_gen_id, "Failed to encode frame");
                        return make_error("Failed to encode frame " + std::to_string(i), 500);
                    }
                    frames_arr.push_back(frame_b64);
                }
                video_obj["frames"] = frames_arr;
                video_obj["fps"] = video->fps > 0 ? video->fps : fps;
            } else {
                std::vector<uint8_t> mp4_data = encode_mp4(video);

                if (!mp4_data.empty()) {
                    if (response_format == "b64_json") {
                        video_obj["b64_json"] = base64::encode(
                            reinterpret_cast<const char *>(mp4_data.data()), mp4_data.size());
                        video_obj["format"] = "mp4";
                    } else {
                        std::string filename = "video_" + std::to_string(created) + ".mp4";
                        std::string filepath = std::string(TEMP_DIR) + filename;

                        FILE * fp = fopen(filepath.c_str(), "wb");
                        if (fp) {
                            fwrite(mp4_data.data(), 1, mp4_data.size(), fp);
                            fclose(fp);
                            video_obj["url"] = "file://" + filepath;
                            video_obj["format"] = "mp4";
                        } else {
                            video_obj["url"] = "data:video/mp4;base64," + base64::encode(
                                reinterpret_cast<const char *>(mp4_data.data()), mp4_data.size());
                            video_obj["format"] = "mp4";
                        }
                    }
                } else {
                    LOG_WRN("server_video: MP4 encoding not available, returning individual frames\n");
                    json frames_arr = json::array();
                    for (int i = 0; i < video->num_frames; i++) {
                        std::string frame_b64 = encode_frame_base64(&video->frames[i]);
                        if (!frame_b64.empty()) {
                            frames_arr.push_back(frame_b64);
                        }
                    }
                    video_obj["frames"] = frames_arr;
                    video_obj["fps"] = video->fps > 0 ? video->fps : fps;
                    video_obj["format"] = "frames";
                }
            }

            // THE MODEL THAT RAN, not the model that was asked for. `model`
            // here is the request's string, which DEFAULTS to "animatediff" --
            // so a genuine LTX-2.5 render came back labelled "animatediff",
            // contradicting its own audio track, frame count and server log.
            // The loaded path is set by the loader and cannot disagree with
            // what generated these frames.
            video_obj["model"] = server_response_model_id(video_ctx.get_model_path(), model);
            video_obj["taylor_profile"] = ltx2_taylor_profile_name(taylor_profile);
            {
                int tt_n = 0, tt_comp = 0, tt_ext = 0;
                float tt_sp = 1.0f;
                llama_video_diffusion_get_last_taylor_telemetry(
                    video_ctx.ctx, &tt_n, &tt_comp, &tt_ext, &tt_sp);
                video_obj["taylor_telemetry"] = json{
                    {"n_steps",               tt_n},
                    {"steps_computed",        tt_comp},
                    {"steps_extrapolated",    tt_ext},
                    {"effective_speedup_est", tt_sp},
                };
            }
            data.push_back(video_obj);

            llama_video_diffusion_free_video(video);
        }

        video_ctx.is_generating.store(false);

        // Persist completion
        {
            int64_t completed_at = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            db_generation_complete(this->db, i2v_gen_id, completed_at,
                                   "", "", 0, "mp4", num_frames, fps);
        }

        json response = {
            {"created", created},
            {"data", data}
        };

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // GET /v1/videos/status
    //
    // Get current video generation status
    //
    // Response:
    // {
    //   "is_generating": true/false,
    //   "current_frame": 5,
    //   "total_frames": 16,
    //   "current_step": 10,
    //   "total_steps": 25,
    //   "progress": 0.25,
    //   "eta_seconds": 60.0
    // }
    //
    this->post_videos_cancel = [this](const server_http_req &) -> server_http_res_ptr {
        // Deliberately does NOT take video_ctx.mtx: a render holds it for its
        // whole run, so a cancel that waited for it would arrive after the
        // thing it was cancelling had finished.
        const bool running = video_ctx.is_generating.load();
        if (video_ctx.ctx) {
            llama_video_diffusion_cancel(video_ctx.ctx);
        }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        // "cancelling", not "cancelled": the render ends at its next denoising
        // step. A caller that needs the transition polls /v1/videos/status.
        res->data = safe_json_to_str(json{
            {"status", running ? "cancelling" : "idle"},
            {"was_generating", running}
        });
        return res;
    };

    this->get_videos_status = [this](const server_http_req &) -> server_http_res_ptr {
        // THE SNAPSHOT, NOT THE CONTEXT. Every field below is read without
        // taking `video_ctx.mtx`, because a generation holds that mutex for its
        // whole run and this is the endpoint a client polls to watch the
        // generation. See the snapshot note in server-video.h.
        const bool        model_ready      = video_ctx.ready_snapshot.load();
        const std::string video_model_path = video_ctx.model_path_now();
        std::string video_lora_path;
        float       video_lora_scale = 0.0f;
        video_ctx.get_lora_now(video_lora_path, video_lora_scale);
        const json        video_model_id   = video_model_path.empty()
                                                 ? json(nullptr)
                                                 : json(server_response_model_id(video_model_path, ""));
        const json        video_model_pathj = video_model_path.empty()
                                                 ? json(nullptr)
                                                 : json(video_model_path);

        const int native_w = video_ctx.width_snapshot.load();
        const int native_h = video_ctx.height_snapshot.load();

        bool is_gen = video_ctx.is_generating.load();
        int current_frame = video_ctx.current_frame.load();
        int total_frames = video_ctx.total_frames.load();
        int current_step = video_ctx.current_step.load();
        int total_steps = video_ctx.total_steps.load();

        // Progress is the STEP fraction alone. The old frames*steps formula
        // double-counted: the video pipelines report the segment's frame span
        // as complete at every step within it while the step counter already
        // runs over the whole render, so the sum reached done=1250 of
        // total=1225 at the last step of a 49-frame/25-step render --
        // progress 1.020408, reported verbatim to a client whose contract
        // says [0, 1] (external contract test, 2026-09-04). The step counter
        // is whole-render by construction (seg*steps + i + 1 of
        // steps*n_segments), so its fraction is exact; frames stay in the
        // response as display fields. Clamped anyway: a contract field
        // must not depend on every future callback getting this right.
        float progress = 0.0f;
        if (total_steps > 0) {
            progress = std::min(1.0f, (float) current_step / (float) total_steps);
        }

        // Simple ETA estimation
        float eta = 0.0f;
        if (is_gen && progress > 0.0f && progress < 1.0f) {
            // Rough estimate: assume 2 seconds per step
            eta = (float) (total_steps - current_step) * 2.0f;
        }

        // WHAT IS HOLDING THE DEVICE, in the one place a client is told to look.
        //
        // The training routes refuse with "the GPU is held by <this string>;
        // poll GET /v1/videos/status". Until now that pointed at an endpoint
        // that could not see the thing being named: `is_generating` covers a
        // render but not a model load, and neither covers the test hook. A
        // caller sent here found is_generating false and no explanation, and the
        // suggested `POST /v1/videos/cancel` could not help them.
        //
        // null when the device is free. `is_generating` is unchanged and still
        // means strictly "a render loop is running" -- this is the wider fact.
        std::string device_holder;
        const bool device_busy = video_generation_active(device_holder);

        json response = {
            {"is_generating", is_gen},
            {"device_busy", device_busy},
            {"device_busy_with", device_busy ? json(device_holder) : json(nullptr)},
            // Pipeline callbacks describe latent/segment spans, not decoded frames.
            {"frame_progress_available", false},
            {"phase", !is_gen ? "idle" : (total_steps > 0 && current_step >= total_steps)
                ? "finishing" : current_step > 0 ? "denoising" : "preparing"},
            {"current_frame", current_frame},
            {"total_frames", total_frames},
            {"current_step", current_step},
            {"total_steps", total_steps},
            {"progress", progress},
            {"eta_seconds", eta},
            {"model_loaded", model_ready},
            // WHICH model, not just whether one is loaded.
            //
            // `model_loaded` alone is not reconcilable by a client: GET
            // /v1/diffusion/models describes the IMAGE context, and a video
            // model living in the video context appears nowhere in it, so a UI
            // holding a selection could not tell a live load from a stale one
            // across a server restart. Named by installed filename, which is
            // what /v1/videos/models/load and `model` on a generation both take.
            {"model",      video_model_id},
            {"model_path", video_model_pathj},
            // WHICH ADAPTER IS MERGED INTO THAT MODEL. A merged adapter is
            // indistinguishable from base weights by inspection, and the
            // render-time `lora` field cannot tell anyone what they are
            // actually holding -- this is the only place identity survives.
            {"lora",       video_lora_path.empty() ? json(nullptr) : json(video_lora_path)},
            {"lora_scale", video_lora_path.empty() ? json(nullptr) : json(video_lora_scale)},
            // WHAT RESOLUTION THIS MODEL RENDERS AT, so a client can stop
            // offering sizes the server will discard and stop labelling a clip
            // with a size it does not have (P1-4). Null when nothing is loaded.
            // `size_is_request_controlled` says whether asking for a different
            // size would achieve anything. ALWAYS FALSE HERE, and that is the
            // honest answer rather than a placeholder: this endpoint reports the
            // subsystem's state and has no request in hand, so it cannot know
            // whether the caller is about to attach an `image`. The text-only
            // case -- where the legacy txt2vid path reads the loaded geometry
            // and discards the request's `size` -- is the one it can speak for,
            // and it is false there.
            //
            // The conditional behaviour lives on the generation path, not here:
            // with an `image` present the size IS load-bearing (the conditioning
            // frame is resized to it) and a mismatch is a 400 naming the size
            // that would work. A client planning an img2vid request should read
            // `native_size` above and send that.
            {"width",  native_w > 0 ? json(native_w) : json(nullptr)},
            {"height", native_h > 0 ? json(native_h) : json(nullptr)},
            {"native_size", native_w > 0 && native_h > 0
                                ? json(std::to_string(native_w) + "x" + std::to_string(native_h))
                                : json(nullptr)},
            {"size_is_request_controlled", false},
            // The loaded model's frame-count constraint, so a client can offer
            // only counts that will be accepted instead of discovering the rule
            // from a 400. This endpoint already answers "what is the video
            // subsystem's current state, and is a model loaded" -- the loaded
            // model's frame rule is part of that answer, and it is the only
            // video GET the web UI already calls, so no new route is needed.
            {"frames", video_frames_snapshot(video_ctx)},
            // P2-5. The numeric bounds the generation handler enforces, beside
            // the frame rule it already published. Same reasoning: a form that
            // clamps against a constant in the bundle is clamping against
            // whatever build produced the bundle, which is not necessarily the
            // build answering the request.
            {"limits", {
                {"steps",     {{"min", MIN_STEPS},  {"max", MAX_STEPS}}},
                {"cfg_scale", {{"min", MIN_CFG_SCALE}, {"max", MAX_CFG_SCALE}}},
                {"fps",       {{"min", 1},          {"max", MAX_FPS}}},
                {"dimension", {{"min", MIN_DIMENSION}, {"max", MAX_DIMENSION},
                               {"multiple_of", VIDEO_BLOCK_SIZE}}}
            }}
        };

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // GET /v1/videos/history
    //
    // List past video generations from the database
    //
    // A video generation id is "vid-" + the server's random_string() (see the
    // txt2vid and img2vid handlers). Anything else is refused before the
    // database is asked, the way the image route refuses a malformed id.
    auto valid_video_id = [](const std::string & id) {
        return id.size() > 4 && id.compare(0, 4, "vid-") == 0 &&
               std::all_of(id.begin() + 4, id.end(), [](unsigned char c) {
                   return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
               });
    };

    this->delete_video_generation = [this, valid_video_id](const server_http_req & req) -> server_http_res_ptr {
        const std::string id = req.get_param("id");
        if (!valid_video_id(id)) {
            return make_error("Invalid video generation ID", 400);
        }
        if (!server_db_available(this->db)) {
            return make_error("Database persistence not configured", 501);
        }
        if (!db_generation_delete(this->db, id, "video")) {
            return make_error("Video generation not found", 404);
        }
        // The bytes go with the row. A store that kept the file after the
        // record was forgotten would fill the disk with clips nothing can name.
        if (video_artifacts) video_artifacts->remove(id);
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = "{\"deleted\":true}";
        return res;
    };

    this->delete_videos_history = [this](const server_http_req & req) -> server_http_res_ptr {
        // See the note on delete_images_history: an unconfirmed bulk delete is
        // refused, because a route that answers a bare URL gets called by
        // anything probing whether it exists.
        if (req.get_param("confirm") != "delete-all") {
            return make_error("This deletes EVERY video generation row on this server and cannot "
                              "be undone. Repeat with ?confirm=delete-all if that is what you "
                              "want. Nothing was deleted.", 400);
        }
        if (!server_db_available(this->db)) {
            return make_error("Database persistence not configured", 501);
        }
        const int n = db_generations_delete_all(this->db, "video");
        // Bytes as well as rows: see the per-row delete above.
        const int files = video_artifacts ? video_artifacts->remove_all() : 0;
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(json{{"deleted", n}, {"artifacts_deleted", files}});
        return res;
    };

    this->get_videos_history = [this](const server_http_req & req) -> server_http_res_ptr {
        if (!server_db_available(this->db)) {
            return make_error("Database persistence not configured", 501);
        }

        int limit  = 50;
        int offset = 0;
        {
            std::string s = req.get_param("limit");
            if (!s.empty()) { limit = std::atoi(s.c_str()); }
            s = req.get_param("offset");
            if (!s.empty()) { offset = std::atoi(s.c_str()); }
        }

        auto gens = db_generations_list(this->db, "video", limit, offset);
        json response = {
            {"object", "list"},
            {"data", json::array()}
        };
        for (auto & g : gens) {
            // THE ROW SAYS WHETHER THE CLIP IS STILL THERE. Without this a
            // client can only find out by requesting the bytes and reading a
            // 404, so the gallery would have to render every historical row as
            // playable and discover otherwise on click. Present means on disk
            // now, absent means record only.
            if (video_artifacts) {
                // DB rows carry NULL columns as literal json null; ordered_json
                // value() on a null throws type_error.306 and the throw killed
                // the process (observed on 48.92, 2026-09-24). Read through the
                // null-safe helper instead.
                const std::string id = json_value(g, "id", std::string());
                const int64_t retained = video_artifacts->bytes(id);
                if (retained > 0) {
                    g["artifact"] = json{
                        {"url",   server_video_artifacts::url(id)},
                        {"mime",  "video/mp4"},
                        {"bytes", retained},
                    };
                }
            }
            response["data"].push_back(g);
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };

    //
    // POST /v1/videos/models/load
    //
    // Load a video model into the VIDEO context, without generating anything.
    // See the declaration in server-video.h for why this route has to exist.
    //
    this->post_videos_models_load = [this](const server_http_req & req) -> server_http_res_ptr {
        // BEFORE EVERYTHING, INCLUDING MODEL RESOLUTION: this route was the one
        // hole in the training interlock. Both generation handlers refuse under
        // a training job, but a LOAD is the allocation itself -- it pulls a
        // multi-GB video model into the VRAM the training memory gate measured
        // as free, with no render needed to do the damage.
        //
        // CLAIMED FIRST, CHECKED SECOND, and the claim is taken at the very top
        // rather than down where the load begins. Review finding: reading the
        // training latch here and setting the key hundreds of lines later left
        // exactly the window the interlock exists to close -- a training POST
        // landing between the two saw a clear video latch, claimed, and both
        // sides proceeded. The claim now precedes every read and every byte
        // allocated, so there is no interval in which this handler is running
        // and the device reads as free.
        //
        // A request that goes on to 404 therefore holds the claim for the
        // microseconds it takes to look a name up in the registry. That is the
        // deliberate trade: a few microseconds of false "busy" against a
        // multi-second load that was invisible.
        //
        // THAT SMALL BOUND IS SPECIFIC TO THIS ROUTE and does not generalise:
        // everything between this claim and the load here is a registry lookup.
        // The generation routes claim across an image decode and a lock a render
        // holds for its whole run, and say so at their own call sites.
        video_activity_guard device{ "a video model load" };
        if (auto busy = video_claim_then_check(device)) { return busy; }

        // THE FAST PATH, FIRST, BEFORE ANY LOCK IS TOUCHED.
        //
        // Phase 1 review F3. `resolve_and_load_video_model` calls
        // `video_ctx.swap_model`, which takes `video_ctx.mtx` -- and a render
        // holds that mutex for its entire run. A load issued 12 s into a
        // 389 s render therefore never answered: measured HTTP 000 after a 20 s
        // client timeout. The UI awaits this call with `modelLoading = true`,
        // so switching models mid-render froze the model picker for minutes to
        // hours (the frozen state Phase 1 set out to remove, reintroduced on a
        // new surface) and each such click pinned an HTTP worker thread for the
        // duration.
        //
        // Both generation handlers already open with exactly this check, for
        // exactly this reason. The answer is knowable in microseconds from an
        // atomic and it is the same answer the caller would get minutes later,
        // so there is nothing to gain by making them wait for it.
        //
        // `swap_model` re-checks `is_generating` under the lock, so this is a
        // courtesy, not the correctness guarantee -- a race that slips past
        // here still refuses safely inside.
        if (video_ctx.is_generating.load()) {
            return make_error(
                "A video generation is in progress; the model cannot be changed until it "
                "finishes. Poll GET /v1/videos/status for progress, or POST "
                "/v1/videos/cancel to stop it.", 503);
        }
        // THE EXCLUSION WITH UNLOAD RUNS BOTH WAYS. Unload refuses while a load
        // holds the registry; a load must likewise refuse while an unload holds
        // it, or this sequence frees the weights the load just reported ready:
        // unload passes its check -> load claims, swaps in a model -> unload's
        // free runs on the new model. `mtx` keeps that from being a
        // use-after-free, but a 200/202 "ready" followed by an empty slot is a
        // lie to the caller either way. Only unloads are asked about here: a
        // same-model load in flight keeps its 202 below, and renders are the
        // 503 above.
        if (video_activity_held_by("a video model unload")) {
            return make_error("A video model unload is in progress; wait for it to finish "
                              "(poll GET /v1/videos/models/status) before loading.", 409);
        }

        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception &) {
            return make_error("Request body must be JSON", 400);
        }

        const std::string model = json_value(body, "model", std::string());
        if (model.empty()) {
            return make_error("'model' is required. GET /v1/diffusion/models lists everything the "
                              "server has indexed; pass the installed filename of a video model.",
                              400);
        }

        // THE ADAPTER IS PART OF THE LOADED IDENTITY, not a render-time knob.
        // A merge folds the adapter into the weights and cannot be undone, so
        // changing it (including removing it) means reloading the model -- and
        // this request is that reload. Empty means "no adapter" and is valid.
        //
        // READ BY TYPE, NOT BY json_value. json_value falls back to its default
        // on a type mismatch, so {"lora": 5} meant "no adapter" and the base
        // model loaded with a 202 -- from the outside, indistinguishable from
        // an adapter that does nothing, which is the exact failure the merge
        // contract exists to prevent. A wrong type is a 400 naming the field.
        std::string lora;
        float       lora_scale = 1.0f;
        {
            std::string type_err;
            if (!video_req_str(body, "lora", std::string(), lora, type_err) ||
                !video_req_float(body, "lora_scale", 1.0f, lora_scale, type_err)) {
                return make_error(type_err, 400);
            }
        }
        if (!std::isfinite(lora_scale) || lora_scale < 0.0f) {
            return make_error("'lora_scale' must be a finite non-negative number", 400);
        }
        std::string lora_path;
        if (auto err = resolve_video_lora_info(lora, lora_path)) {
            return err;
        }

        // The claim is already held; name it as soon as the name is KNOWN, which
        // is here and not after resolution -- the label describes what the
        // caller asked for, and the resolution below is part of what the claim
        // covers. It is a display string, never a validated identity, which is
        // why it goes through video_latch_safe_name() rather than being trusted.
        // Renamed rather than re-taken, so the claim stays continuous.
        device.rename(video_latch_phrase("a video model load", model));
        video_test_stall_after_claim();

        // Resolve + category-check WITHOUT touching weights: 404s and wrong-
        // category 400s answer in microseconds regardless of what else the
        // server is doing.
        diffusion_model_info info;
        if (auto err = resolve_video_model_info(model, info)) {
            return err;
        }

        // Idempotency, spelled out per state:
        //  - the model is already loaded and ready -> 200 "ready", a no-op;
        //  - the SAME model is mid-load           -> 202 again, same poll URL;
        //  - a DIFFERENT model is mid-load        -> 409, one slot, one loader.
        const int lc = video_ctx.lifecycle.load();
        if (lc == VIDEO_LIFECYCLE_LOADING) {
            std::string loading, lerr, evicting;
            video_ctx.get_load_meta(loading, lerr, evicting);
            if (loading == model) {
                return videos_load_accepted(model, evicting);
            }
            return make_error("A different video model ('" + loading + "') is currently loading; "
                              "this server has one video slot. Poll GET /v1/videos/models/status.",
                              409);
        }
        if (info.path == video_ctx.model_path_now() && video_ctx.ready_snapshot.load()) {
            std::string resident_lora;
            float resident_scale = 0.0f;
            video_ctx.get_lora_now(resident_lora, resident_scale);
            // IDENTITY IS THE MODEL-ADAPTER PAIR, not the model alone. A merge
            // is irreversible, so "the same model with a different adapter" and
            // "the same model with no adapter" are both real reloads; returning
            // 200 here would silently serve the previously merged adapter to a
            // caller who asked for a different one (or none at all).
            if (resident_lora == lora_path &&
                (lora_path.empty() || resident_scale == lora_scale)) {
                return videos_load_ready_response(model);
            }
        }

        // `wait: true` keeps the old synchronous behaviour for callers that
        // want one round trip and can afford to hold the connection open.
        const bool wait = json_value(body, "wait", false);

        // What this load will evict, for the coordinator's bookkeeping. The
        // single video slot means loading is always potentially an eviction.
        const std::string evicts = video_ctx.model_path_now();

        if (wait) {
            // `device` (claimed at handler entry) already covers this branch --
            // no second entry is taken, and it is released when this handler
            // returns, which is after swap_model has finished.
            video_ctx.lifecycle.store(VIDEO_LIFECYCLE_LOADING);
            video_ctx.set_load_meta(model, "", evicts);
            const bool ok = video_ctx.swap_model(info.path, lora_path, lora_scale);
            if (!ok || !video_ctx.ready_snapshot.load()) {
                video_ctx.lifecycle.store(VIDEO_LIFECYCLE_FAILED);
                video_ctx.set_load_meta("", "swap_model failed for '" + model +
                                        (lora_path.empty() ? "" : "' + LoRA '" + lora) +
                                        "' -- see server log", evicts);
                return make_error("Failed to load requested video model: " + model, 500);
            }
            video_ctx.set_load_meta("", "", "");
            // EXPLICIT, NOT INHERITED: publish_snapshot deliberately refuses to
            // touch a LOADING lifecycle (it is the loader's to resolve), so the
            // sync path must store READY itself. The comment that used to sit
            // here claimed the snapshot had done it -- wrong, and the strand it
            // caused (state=loading forever, every different-model load 409ing)
            // was found the day the bench used wait:true (2026-09-03).
            video_ctx.lifecycle.store(VIDEO_LIFECYCLE_READY);
            return videos_load_ready_response(model);
        }

        // ASYNC: mark LOADING before the thread starts so a poll between
        // accept and thread-spawn never sees a stale "unloaded".
        video_ctx.lifecycle.store(VIDEO_LIFECYCLE_LOADING);
        video_ctx.set_load_meta(model, "", evicts);
        if (video_ctx.loader.joinable()) {
            video_ctx.loader.join();  // previous load is terminal by state machine; join is instant
        }
        // The claim taken at handler entry OUTLIVES this handler: the loader
        // thread is what finishes the work, so the thread inherits the entry and
        // removes it. `release()` disarms the local guard so the claim is never
        // dropped between here and the thread taking ownership.
        const uint64_t load_key = device.release();
        try {
            video_ctx.loader = std::thread([this, model, path = info.path, lora_path, lora_scale, evicts, load_key]() {
                struct key_guard {
                    uint64_t k;
                    ~key_guard() { video_activity_remove(k); }
                } kg{ load_key };
                const bool ok = video_ctx.swap_model(path, lora_path, lora_scale);
                if (ok && video_ctx.ready_snapshot.load()) {
                    video_ctx.set_load_meta("", "", "");
                    video_ctx.lifecycle.store(VIDEO_LIFECYCLE_READY);
                } else {
                    video_ctx.set_load_meta("", "loading '" + model + "' failed -- the file resolved and "
                                            "is a video model, but the pipeline did not become ready; "
                                            "see the server log for the component that refused", evicts);
                    video_ctx.lifecycle.store(VIDEO_LIFECYCLE_FAILED);
                }
            });
        } catch (const std::exception & e) {
            // THE ONLY UNBOUNDED CONSEQUENCE IN THIS ROUTE. The entry was handed
            // to a thread that does not exist, so nothing would ever remove it
            // and EVERY training job would be refused for the life of the
            // process. Take it back, and leave the lifecycle terminal rather
            // than stuck in LOADING (which 409s every subsequent load).
            video_activity_remove(load_key);
            video_ctx.set_load_meta("", std::string("could not start the loader thread for '") +
                                    model + "': " + e.what(), evicts);
            video_ctx.lifecycle.store(VIDEO_LIFECYCLE_FAILED);
            return make_error(std::string("Could not start the video model loader thread: ") + e.what(), 500);
        }
        return videos_load_accepted(model, evicts);
    };

    // GET /v1/videos/models/status -- the poll half of the async contract.
    // Entirely lock-free (atomics + microsecond meta_mtx copies): it answers
    // during loads AND during renders, which is its whole reason to exist.
    this->post_videos_models_unload = [this](const server_http_req &) -> server_http_res_ptr {
        // THE ONLY WAY TO GIVE THE GPU BACK WITHOUT A RESTART. A merged adapter
        // cannot be un-merged and a resident video model holds tens of GB; before
        // this route, "release the slot" meant bouncing the whole server, which
        // takes every other model on the host down with it.
        //
        // Claimed and checked exactly as a load is, so an unload cannot race a
        // render or a load in flight: both answer 409 here rather than freeing
        // weights something is reading.
        video_activity_guard device{ "a video model unload" };
        if (auto busy = video_claim_then_check(device)) { return busy; }

        // A load holds its claim from handler entry, BEFORE the lifecycle flips
        // to LOADING (that happens once the background loader starts), so the
        // lifecycle check below cannot see a load that is still resolving its
        // model. The activity registry can.
        std::string other;
        if (video_activity_other_holder(device.key, other)) {
            return make_error("The video device is held by " + other + "; wait for it to finish "
                              "(poll GET /v1/videos/models/status) before unloading.", 409);
        }
        if (video_ctx.lifecycle.load() == VIDEO_LIFECYCLE_LOADING) {
            std::string loading, lerr, evicting;
            video_ctx.get_load_meta(loading, lerr, evicting);
            return make_error("A video model ('" + loading + "') is currently loading; wait for it "
                              "to finish (poll GET /v1/videos/models/status) before unloading.", 409);
        }

        const std::string was = video_ctx.model_path_now();
        std::string was_lora;
        float was_scale = 0.0f;
        video_ctx.get_lora_now(was_lora, was_scale);
        video_ctx.unload();
        // publish_snapshot() deliberately keeps a FAILED verdict (and its error
        // text) until the next load clears it, so a poller sees the terminal
        // error. An explicit unload IS that clearing: the caller asked for an
        // empty slot, and the status route must agree with the 200 below.
        video_ctx.set_load_meta("", "", "");
        video_ctx.lifecycle.store(VIDEO_LIFECYCLE_UNLOADED);

        // Idempotent: unloading an empty slot is a 200 that says so, not an
        // error, because the caller's goal (an empty slot) is met either way.
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(json{
            {"object",       "video_model"},
            {"state",        "unloaded"},
            {"model_loaded", false},
            {"unloaded",     was.empty() ? json(nullptr) : json(was)},
            {"lora",         was_lora.empty() ? json(nullptr) : json(was_lora)},
            {"lora_scale",   was_lora.empty() ? json(nullptr) : json(was_scale)},
        });
        return res;
    };

    this->get_videos_models_status = [this](const server_http_req &) -> server_http_res_ptr {
        std::string loading, lerr, evicting;
        video_ctx.get_load_meta(loading, lerr, evicting);
        const int lc = video_ctx.lifecycle.load();
        std::string status_lora;
        float       status_scale = 0.0f;
        video_ctx.get_lora_now(status_lora, status_scale);
        json response = {
            {"object",   "video_model_status"},
            {"state",    video_lifecycle_name(lc)},
            {"model",    video_ctx.model_path_now()},
            {"loading",  loading.empty() ? json(nullptr) : json(loading)},
            {"evicts",   evicting.empty() ? json(nullptr) : json(evicting)},
            {"error",    lerr.empty() ? json(nullptr) : json(lerr)},
            // THE ADAPTER IS PART OF THE LOADED IDENTITY and this is the route
            // callers poll to learn what is loaded, so it has to say. A merged
            // model is indistinguishable from the base by inspection; without
            // these two keys a client that reloaded with an adapter had no way
            // to confirm the merge took, and the HTTP contract run caught
            // exactly that: 384/384 pairs applied, 200 answered, status silent.
            {"lora",       status_lora.empty() ? json(nullptr) : json(status_lora)},
            {"lora_scale", status_lora.empty() ? json(nullptr) : json(status_scale)},
            // How many pixel frames the context can continue from (the previous
            // LTX-2.5 render's overlap tail), 0 when none: the film job's
            // "can I chain the next shot" answer.
            {"carry_frames", video_ctx.ctx ? llama_video_diffusion_carry_frames(video_ctx.ctx) : 0},
            // WHETHER THE RESIDENT MODEL CAN TAKE MSR SUBJECT REFERENCES at all.
            // The generation route refuses `references` with a named 400 when it
            // cannot, so a UI that offers reference slots only against this flag
            // never shows a control the server is guaranteed to refuse -- the
            // same honest-gate reasoning as `carry_frames` for `continue`.
            {"references_supported",
             video_ctx.ctx
                 ? json(llama_video_diffusion_references_supported(video_ctx.ctx) != 0)
                 : json(false)},
            {"generating", video_ctx.is_generating.load()},
            {"width",    video_ctx.width_snapshot.load()},
            {"height",   video_ctx.height_snapshot.load()},
            {"frames",   video_frames_snapshot(video_ctx)},
            // Stable identity for external coordinators: the machine id the DB
            // crash-reconciliation keys on, plus the listen port. Never the
            // bind address (fleet-wide 0.0.0.0 made those identical once).
            {"instance", {
                {"machine", instance_machine},
                {"port",    instance_port},
            }},
        };
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(response);
        return res;
    };
}

server_http_res_ptr server_video_routes::videos_load_accepted(const std::string & model,
                                                              const std::string & evicts) {
    std::string lora_path;
    float lora_scale = 0.0f;
    video_ctx.get_lora_now(lora_path, lora_scale);

    json response = {
        {"object",  "video_model_load"},
        {"state",   "loading"},
        {"model",   model},
        {"evicts",  evicts.empty() ? json(nullptr) : json(evicts)},
        {"poll",    "/v1/videos/models/status"},
    };
    auto res = std::make_unique<server_http_res>();
    res->status = 202;
    res->data = safe_json_to_str(response);
    return res;
}

server_http_res_ptr server_video_routes::videos_load_ready_response(const std::string & model) {
    int w = video_ctx.width_snapshot.load(), h = video_ctx.height_snapshot.load();
    std::string lora_path;
    float lora_scale = 0.0f;
    video_ctx.get_lora_now(lora_path, lora_scale);
    json response = {
        {"object",       "video_model"},
        {"state",        "ready"},
        {"model",        model},
        {"model_loaded", true},
        {"lora",         lora_path.empty() ? json(nullptr) : json(lora_path)},
        {"lora_scale",   lora_path.empty() ? json(nullptr) : json(lora_scale)},
        {"width",        w},
        {"height",       h},
        // The constraint the client came for, in the same shape
        // /v1/videos/status reports it, so a caller can use either.
        {"frames",       video_frames_snapshot(video_ctx)},
    };
    auto res = std::make_unique<server_http_res>();
    res->status = 200;
    res->data = safe_json_to_str(response);
    return res;
}

void server_video_routes::set_db(server_db_ctx * db_ctx) {
    db = db_ctx;
}

void server_video_routes::set_model_registry(const server_diffusion_model_registry * reg) {
    registry = reg;
}

void server_video_routes::set_image_model_evictor(std::function<image_eviction_result()> fn) {
    image_evictor = std::move(fn);
}

std::string server_video_routes::evict_image_model_for_device() {
    if (!image_evictor) return std::string();
    image_eviction_result r;
    try {
        r = image_evictor();
    } catch (const std::exception & e) {
        // An evictor that throws must not take the render down with it: the
        // render still works, it may just be slow, which is the state this
        // whole mechanism exists to improve rather than to require.
        return std::string("could not free the image model's device memory (") + e.what() + ")";
    }
    if (r.evicted) {
        std::string line = "freed the image model's device memory";
        if (!r.model.empty()) line += " ('" + r.model + "')";
        LOG_INF("%s: %s before this video render\n", __func__, line.c_str());
        return line;
    }
    if (!r.reason.empty()) {
        LOG_WRN("%s: did not free the image model: %s\n", __func__, r.reason.c_str());
        return r.reason;
    }
    return std::string();
}

server_video_routes::video_eviction_result server_video_routes::evict_video_model_if_idle() {
    video_eviction_result out;

    // The flags first, cheaply, so a busy model is refused without contending
    // for the lock a render holds for its whole run.
    if (video_ctx.is_generating.load()) {
        out.reason = "a video render is in flight, so its model was left resident";
        return out;
    }

    std::unique_lock<std::mutex> lock(video_ctx.mtx, std::try_to_lock);
    if (!lock) {
        // The lock is the last word on "busy": is_generating can go true
        // between the read above and here.
        out.reason = "the video pipeline held the device, so its model was left resident";
        return out;
    }
    if (video_ctx.ctx == nullptr) {
        return out;   // nothing resident, nothing to say
    }

    out.model = video_ctx.model_path;
    lock.unlock();
    video_ctx.unload();
    out.evicted = 1;
    LOG_INF("%s: unloaded the idle video model ('%s') to make room\n", __func__, out.model.c_str());
    return out;
}

void server_video_routes::set_llm_model_evictor(std::function<llm_eviction_result()> fn) {
    llm_evictor = std::move(fn);
}

std::string server_video_routes::evict_llm_models_for_device() {
    if (!llm_evictor) return std::string();
    llm_eviction_result r;
    try {
        r = llm_evictor();
    } catch (const std::exception & e) {
        return std::string("could not free the chat models' device memory (") + e.what() + ")";
    }
    const std::string line = video_llm_eviction_note(r.evicted, r.reason);
    if (r.evicted > 0) {
        LOG_INF("%s: %s before this video render\n", __func__, line.c_str());
    } else if (!line.empty()) {
        LOG_WRN("%s: did not free the chat models: %s\n", __func__, line.c_str());
    }
    return line;
}

bool server_video_routes::is_legacy_video_model_alias(const std::string & model) {
    return model.empty() ||
           model == "animatediff" || model == "animatediff-sd15" || model == "animatediff-sdxl" ||
           model == "cogvideo"    || model == "cogvideox";
}

server_http_res_ptr server_video_routes::resolve_and_load_video_model(const std::string & model,
                                                                     const std::string & lora,
                                                                     float lora_scale) {
    const std::string how_to_list =
        " Request a video model by its installed filename (for example "
        "'my-bundle-q8_0.gguf'); GET /v1/diffusion/models lists everything the "
        "server has indexed.";

    if (registry == nullptr) {
        return make_error("Cannot resolve model '" + model + "': no model registry is available on this server." + how_to_list, 400);
    }

    diffusion_model_info info;
    if (!registry->get_model(model, info)) {
        return make_error("Unknown model '" + model + "'." + how_to_list, 400);
    }

    // Loading an image (or VAE, LoRA, ...) GGUF into the video context would
    // fail silently or produce nonsense frames, so refuse it explicitly. The
    // category comes from the GGUF's architecture metadata, read at scan time
    // without loading weights (see server_diffusion_model_registry::inspect_gguf).
    if (info.category != DIFFUSION_MODEL_VIDEO) {
        return make_error(
            "Model '" + model + "' is not a video model (detected type: '" +
            diffusion_model_category_to_string(info.category) + "', architecture: '" +
            info.architecture + "'). Video generation requires a video-capable model." +
            how_to_list,
            400);
    }

    // THE IDENTITY IS THE MODEL-ADAPTER PAIR, same contract as the explicit
    // load route. A different adapter (including none) on the same model is a
    // real reload, because a merge is irreversible: returning "already loaded"
    // here would silently serve a merged adapter to a caller who asked for a
    // different one -- exactly how a pipeline's MSR-merged 22B loses reference
    // support when the next segment names the bare model.
    // Resolve the adapter first: same validation the explicit load route
    // applies, so an unknown or wrong-category LoRA is refused before any
    // weights are loaded.
    std::string lora_path;
    if (auto err = resolve_video_lora_info(lora, lora_path)) {
        return err;
    }
    std::string resident_lora; float resident_scale = 0.0f;
    video_ctx.get_lora_now(resident_lora, resident_scale);
    if (info.path == video_ctx.get_model_path() &&
        resident_lora == lora_path &&
        (lora_path.empty() || resident_scale == lora_scale)) {
        return nullptr; // already loaded, same adapter
    }

    LOG_INF("%s: auto-loading requested video model '%s' from '%s'%s\n", __func__, model.c_str(), info.path.c_str(),
            lora_path.empty() ? "" : (" with LoRA '" + lora_path + "'").c_str());
    if (!video_ctx.swap_model(info.path, lora_path, lora_scale)) {
        return make_error("Failed to load requested video model: " + model, 500);
    }

    return nullptr;
}

// The resolve-and-check FRONT HALF of the loader, shared by the synchronous
// path above and the async POST /v1/videos/models/load: registry lookup and
// the category guard, no weights touched. Returns nullptr and fills `info` on
// success. Kept beside resolve_and_load_video_model so the two cannot drift.
server_http_res_ptr server_video_routes::resolve_video_lora_info(
    const std::string & lora, std::string & lora_path) {
    // NO ADAPTER IS VALID. Everything else must prove it belongs in the video
    // pipeline, BEFORE a multi-GB model is loaded to hold it.
    lora_path.clear();
    if (lora.empty()) {
        return nullptr;
    }

    const std::string how_to_list =
        " GET /v1/diffusion/models lists everything the server has indexed.";
    if (registry == nullptr) {
        return make_error("Cannot resolve LoRA '" + lora +
                          "': no model registry is available on this server." + how_to_list, 400);
    }

    diffusion_model_info info;
    if (!registry->get_model(lora, info)) {
        return make_error("Unknown LoRA adapter '" + lora + "'." + how_to_list, 404);
    }
    if (info.category != DIFFUSION_MODEL_LORA) {
        return make_error("'" + lora + "' is not a LoRA adapter (detected category: '" +
                          diffusion_model_category_to_string(info.category) + "')." + how_to_list, 400);
    }
    if (info.lora_base_arch != "ltx2.5") {
        return make_error(
            "LoRA adapter '" + lora + "' targets architecture '" + info.lora_base_arch +
            "', but the video pipeline currently merges only LTX-2.5 adapters. Convert the "
            "adapter with: scripts/convert-lora.py --arch ltx25 -i adapter.safetensors "
            "-o adapter.gguf", 400);
    }

    lora_path = info.path;
    return nullptr;
}

server_http_res_ptr server_video_routes::resolve_video_model_info(const std::string & model,
                                                                  diffusion_model_info & info) {
    const std::string how_to_list =
        " GET /v1/diffusion/models lists everything the server has indexed.";
    if (registry == nullptr) {
        return make_error("Cannot resolve model '" + model + "': no model registry is available on this server." + how_to_list, 400);
    }
    if (!registry->get_model(model, info)) {
        return make_error("Unknown model '" + model + "'." + how_to_list, 404);
    }
    if (info.category != DIFFUSION_MODEL_VIDEO) {
        return make_error(
            "Model '" + model + "' is not a video model (detected type: '" +
            diffusion_model_category_to_string(info.category) + "', architecture: '" +
            info.architecture + "'). Video generation requires a video-capable model." +
            how_to_list,
            400);
    }
    return nullptr;
}

bool server_video_routes::is_ready() const {
    return video_ctx.is_ready();
}

server_http_res_ptr server_video_routes::make_error(const std::string & message, int status) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;

    json error_obj = {
        {"error", {
            {"message", message},
            {"type", status >= 500 ? "server_error" : "invalid_request_error"},
            {"code", status}
        }}
    };

    res->data = safe_json_to_str(error_obj);
    return res;
}

std::string server_video_routes::encode_frame_base64(const struct llama_image * frame) {
    if (frame == nullptr || frame->data == nullptr) {
        return "";
    }

    int len = 0;
    unsigned char * png_data = llama_image_encode_png(frame, &len);

    if (png_data == nullptr || len <= 0) {
        return "";
    }

    std::string result = base64::encode(reinterpret_cast<const char *>(png_data), len);
    free(png_data);

    return result;
}

std::string server_video_routes::encode_frames_base64(const struct llama_video * video) {
    if (video == nullptr || video->frames == nullptr || video->num_frames <= 0) {
        return "";
    }

    // This is a simple implementation that returns base64 of first frame
    // Full implementation would concatenate all frames
    return encode_frame_base64(&video->frames[0]);
}

std::vector<uint8_t> server_video_routes::encode_mp4(const struct llama_video * video,
                                                    struct llama_video_ctx * audio_ctx,
                                                    bool * audio_muxed) {
    std::vector<uint8_t> result;
    if (audio_muxed != nullptr) { *audio_muxed = false; }

    if (video == nullptr || video->frames == nullptr || video->num_frames <= 0) {
        return result;
    }

    // RUNTIME, not #ifdef. LLAMA_FFMPEG is defined PRIVATE on the
    // llama-media target, so it was never defined in this translation
    // unit: the `#ifdef LLAMA_FFMPEG` that used to wrap this body was
    // dead in every build, and encode_mp4 returned empty unconditionally --
    // which is why the server always fell back to `frames`. The library
    // already exports the answer as a runtime predicate, so ask it.
    if (!llama_video_available()) {
        return result;
    }

    // Use llama_video_diffusion_export_av to a temp file, then read it back
    // This is a workaround since we don't have in-memory encoding yet

    std::string temp_path = std::string(TEMP_DIR) + "temp_video_" +
        std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count()) + ".mp4";

    // PEEK, not take: the JSON `audio` field still needs the same track, and
    // it is served further down by the take. The pointer is borrowed and is
    // only used for the duration of this call.
    const float * pcm = nullptr;
    int a_frames = 0, a_channels = 0, a_rate = 0;
    if (audio_ctx != nullptr) {
        if (!llama_video_diffusion_peek_audio(audio_ctx, &pcm, &a_frames,
                                                   &a_channels, &a_rate)) {
            pcm = nullptr;
        }
    }

    bool muxed = false;
    if (llama_video_diffusion_export_av(video, temp_path.c_str(), nullptr, 0,
                                             pcm, a_frames, a_channels, a_rate, &muxed)) {
        FILE * fp = fopen(temp_path.c_str(), "rb");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            long size = ftell(fp);
            fseek(fp, 0, SEEK_SET);

            result.resize(size);
            size_t read = fread(result.data(), 1, size, fp);
            fclose(fp);

            if (read != (size_t)size) {
                result.clear();
            }

            // Clean up temp file
            remove(temp_path.c_str());
        }
    }

    // Only claim the container carries audio if we are actually returning that
    // container. An mp4 that failed to read back is served as `frames`, and
    // frames carry no audio.
    if (audio_muxed != nullptr) {
        *audio_muxed = muxed && !result.empty();
    }

    return result;
}

bool server_video_routes::parse_size(const std::string & size_str, int & width, int & height) {
    // Parse "WxH" format
    size_t x_pos = size_str.find('x');
    if (x_pos == std::string::npos) {
        x_pos = size_str.find('X');
    }
    if (x_pos == std::string::npos) {
        return false;
    }

    try {
        width = std::stoi(size_str.substr(0, x_pos));
        height = std::stoi(size_str.substr(x_pos + 1));
    } catch (const std::exception &) {
        return false;
    }

    // Validate reasonable ranges
    if (width < MIN_DIMENSION || width > MAX_DIMENSION || height < MIN_DIMENSION || height > MAX_DIMENSION) {
        return false;
    }

    return true;
}

void server_video_routes::progress_callback(int frame, int total_frames, int step, int total_steps, void * user_data) {
    auto * ctx = static_cast<server_video_ctx *>(user_data);
    if (ctx != nullptr) {
        // Wan reports latent frames (five output frames are two latent frames),
        // and other pipelines report segment spans before decoding. Preserve the
        // requested output total and do not invent decoded-frame progress.
        (void) frame;
        (void) total_frames;
        ctx->current_frame.store(0);
        ctx->current_step.store(step);
        ctx->total_steps.store(total_steps);
    }
}
