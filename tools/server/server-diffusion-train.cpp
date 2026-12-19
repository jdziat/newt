#include "server-diffusion-train.h"
#include "server-common.h"
#include "build-info.h"
#include "base64.hpp"
#include "common.h"
#include "log.h"
#include "llama-media.h"
#include "llama-diffusion.h"
#include "llama-diffusion-internal.h"
#include "server-diffusion.h"
#include "server-video.h"          // video_generation_active()
#include "llama-diffusion-train.h"
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <random>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <fstream>
#include <filesystem>
#include <map>
#include <memory>
#include <limits>
#include <cmath>
#include <sstream>
#include <utility>

namespace fs = std::filesystem;

//
// Minimal self-contained SHA-256 (public domain, adapted for this file only --
// this module has no other need of a crypto dependency, so it is not worth
// wiring OpenSSL into tools/server for one hash of a decoded image).
//
namespace {

struct sha256_ctx {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t  buf[64];
    size_t   buflen = 0;
};

static const uint32_t SHA256_K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
};

static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

static void sha256_transform(sha256_ctx & ctx, const uint8_t * data) {
    uint32_t m[64];
    for (int i = 0; i < 16; i++) {
        m[i] = (uint32_t(data[i*4]) << 24) | (uint32_t(data[i*4+1]) << 16) |
               (uint32_t(data[i*4+2]) << 8) | uint32_t(data[i*4+3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr(m[i-15], 7) ^ rotr(m[i-15], 18) ^ (m[i-15] >> 3);
        uint32_t s1 = rotr(m[i-2], 17) ^ rotr(m[i-2], 19) ^ (m[i-2] >> 10);
        m[i] = m[i-16] + s0 + m[i-7] + s1;
    }
    uint32_t a = ctx.state[0], b = ctx.state[1], c = ctx.state[2], d = ctx.state[3];
    uint32_t e = ctx.state[4], f = ctx.state[5], g = ctx.state[6], h = ctx.state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx.state[0] += a; ctx.state[1] += b; ctx.state[2] += c; ctx.state[3] += d;
    ctx.state[4] += e; ctx.state[5] += f; ctx.state[6] += g; ctx.state[7] += h;
}

static void sha256_init(sha256_ctx & ctx) {
    ctx.state[0]=0x6a09e667; ctx.state[1]=0xbb67ae85; ctx.state[2]=0x3c6ef372; ctx.state[3]=0xa54ff53a;
    ctx.state[4]=0x510e527f; ctx.state[5]=0x9b05688c; ctx.state[6]=0x1f83d9ab; ctx.state[7]=0x5be0cd19;
    ctx.bitlen = 0; ctx.buflen = 0;
}

static void sha256_update(sha256_ctx & ctx, const uint8_t * data, size_t len) {
    ctx.bitlen += uint64_t(len) * 8;
    while (len > 0) {
        size_t take = std::min(len, size_t(64) - ctx.buflen);
        memcpy(ctx.buf + ctx.buflen, data, take);
        ctx.buflen += take;
        data += take;
        len -= take;
        if (ctx.buflen == 64) {
            sha256_transform(ctx, ctx.buf);
            ctx.buflen = 0;
        }
    }
}

static void sha256_final(sha256_ctx & ctx, uint8_t out[32]) {
    uint64_t bitlen = ctx.bitlen; // capture before padding consumes more of the buffer
    ctx.buf[ctx.buflen++] = 0x80;
    if (ctx.buflen > 56) {
        while (ctx.buflen < 64) { ctx.buf[ctx.buflen++] = 0; }
        sha256_transform(ctx, ctx.buf);
        ctx.buflen = 0;
    }
    while (ctx.buflen < 56) { ctx.buf[ctx.buflen++] = 0; }
    for (int i = 7; i >= 0; i--) {
        ctx.buf[ctx.buflen++] = uint8_t(bitlen >> (i * 8));
    }
    sha256_transform(ctx, ctx.buf);

    for (int i = 0; i < 8; i++) {
        out[i*4]   = uint8_t(ctx.state[i] >> 24);
        out[i*4+1] = uint8_t(ctx.state[i] >> 16);
        out[i*4+2] = uint8_t(ctx.state[i] >> 8);
        out[i*4+3] = uint8_t(ctx.state[i]);
    }
}

static std::string sha256_hex(const uint8_t * data, size_t len) {
    sha256_ctx ctx;
    sha256_init(ctx);
    sha256_update(ctx, data, len);
    uint8_t digest[32];
    sha256_final(ctx, digest);
    static const char * hex = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; i++) {
        out[i*2]   = hex[digest[i] >> 4];
        out[i*2+1] = hex[digest[i] & 0xf];
    }
    return out;
}

// A generous but bounded id: same alphabet/length as random_string() so it
// reads consistently with the rest of the server's generated ids.
static std::string gen_batch_id() {
    return "batch_" + random_string();
}

constexpr int         MIN_SHORT_SIDE      = 256;
constexpr size_t      MAX_DECODED_BYTES   = 32ull * 1024 * 1024;
constexpr size_t      MAX_REFERENCES      = 4;
constexpr size_t      MAX_ITEMS_PER_BATCH = 10000;
constexpr size_t      CAPTION_WARN_CHARS  = 2000;

// Per-request caps (CRITICAL fixes from Task 4 review): the per-item 32 MB
// decoded-size check above bounds one image, not one POST .../items call --
// pass 1 decodes and holds every item (plus up to 4 references each)
// simultaneously before writing anything, so an unbounded call could
// transiently allocate tens of GB. This endpoint is explicitly designed for
// repeated small appends, so a low per-call item cap costs a well-behaved
// caller nothing.
constexpr size_t MAX_ITEMS_PER_REQUEST      = 64;
// Bounds transient memory to roughly three max-sized (32 MB) images
// regardless of MAX_ITEMS_PER_REQUEST or how many references are attached to
// each item. Real training images are typically far below the per-item cap
// (a decoded 512x512 RGB frame is <1 MB), so this only constrains requests
// that deliberately pack many near-cap-sized uploads into one call.
constexpr size_t MAX_REQUEST_DECODED_BYTES  = 96ull * 1024 * 1024;

// Cap the base64 payload itself BEFORE calling base64::decode, so a request
// cannot force a large allocation there before any image-specific check runs
// (a cheap, request-shape-only guard -- see decode_b64_image). Sized well
// above MAX_DECODED_BYTES so an uncompressed/near-lossless format (BMP, TGA)
// at the decoded-size cap still fits after base64's ~4/3 expansion; this does
// NOT replace the post-decode 32 MB check below, since a compressed format
// (PNG/JPEG) can still decode to far more bytes than its compressed size.
constexpr size_t MAX_COMPRESSED_BYTES = 48ull * 1024 * 1024;
constexpr size_t MAX_B64_CHARS        = ((MAX_COMPRESSED_BYTES + 2) / 3) * 4 + 4;

// ── STRICTLY TYPED REQUEST FIELDS ───────────────────────────────────────────
//
// `json_value` (server-common.h) answers the DEFAULT when the field is present
// but of the wrong type, logging a line no HTTP client ever sees. So
// `{"rank": "32"}` trained at the default rank while the response said 202, and
// the caller had no way to learn their value was dropped -- the same defect the
// unknown-key check already refuses, arriving through a different door.
//
// These read a field ONLY when its type is right, and set `err` naming the
// field and the type otherwise. A missing field is not an error: `def` stands.
//
// An integer accepts a JSON float with an integral value (a client that writes
// 32.0 means 32), and refuses a fractional one rather than truncating it.
static const char * json_type_word(const common_json & v) {
    if (v.is_string())  return "a string";
    if (v.is_boolean()) return "a boolean";
    if (v.is_array())   return "an array";
    if (v.is_object())  return "an object";
    if (v.is_null())    return "null";
    if (v.is_number())  return "a number";
    return "an unexpected type";
}

static bool req_int(const common_json & b, const char * key, int def,
                    int & out, std::string & err) {
    out = def;
    if (!b.contains(key) || b.at(key).is_null()) { return true; }
    const auto & v = b.at(key);
    if (v.is_number()) {
        // Check before narrowing: JSON integers may exceed int, and converting
        // an out-of-range floating-point value to an integer is undefined.
        const double d = v.get<double>();
        if (!std::isfinite(d) || d < std::numeric_limits<int>::min() ||
                d > std::numeric_limits<int>::max()) {
            err = std::string("'") + key + "' is outside the supported integer range, got " + v.dump();
            return false;
        }
        if (std::trunc(d) == d) { out = static_cast<int>(d); return true; }
        err = std::string("'") + key + "' must be a whole number, got " + v.dump();
        return false;
    }
    err = std::string("'") + key + "' must be a whole number, got " + json_type_word(v);
    return false;
}

static bool req_float(const common_json & b, const char * key, float def,
                      float & out, std::string & err) {
    out = def;
    if (!b.contains(key) || b.at(key).is_null()) { return true; }
    const auto & v = b.at(key);
    if (v.is_number()) { out = v.get<float>(); return true; }
    err = std::string("'") + key + "' must be a number, got " + json_type_word(v);
    return false;
}

static bool req_bool(const common_json & b, const char * key, bool def,
                     bool & out, std::string & err) {
    out = def;
    if (!b.contains(key) || b.at(key).is_null()) { return true; }
    const auto & v = b.at(key);
    if (v.is_boolean()) { out = v.get<bool>(); return true; }
    err = std::string("'") + key + "' must be true or false, got " + json_type_word(v);
    return false;
}

static bool req_str(const common_json & b, const char * key, const std::string & def,
                    std::string & out, std::string & err) {
    out = def;
    if (!b.contains(key) || b.at(key).is_null()) { return true; }
    const auto & v = b.at(key);
    if (v.is_string()) { out = v.get<std::string>(); return true; }
    err = std::string("'") + key + "' must be a string, got " + json_type_word(v);
    return false;
}

} // namespace

// ────────────────────────────────────────────────────────────────────────
// diffusion_train_store
// ────────────────────────────────────────────────────────────────────────

diffusion_train_store::diffusion_train_store(std::string models_dir)
    : models_dir_(std::move(models_dir)) {
    load_from_disk_();
}

std::string diffusion_train_store::root_() const {
    fs::path p = fs::path(models_dir_) / "training" / "batches";
    return p.string();
}

std::string diffusion_train_store::batch_dir_(const std::string & id) const {
    fs::path p = fs::path(root_()) / id;
    return p.string();
}

static int64_t now_unix() {
    return (int64_t) std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

void diffusion_train_store::load_from_disk_() {
    std::error_code ec;
    fs::path root = root_();
    if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) {
        return;
    }
    for (const auto & entry : fs::directory_iterator(root, ec)) {
        if (ec || !entry.is_directory()) {
            continue;
        }
        diffusion_train_batch b;
        b.id      = entry.path().filename().string();
        b.name    = b.id;
        b.created = now_unix();

        // batch.json: name/created/defaults (best-effort; missing/garbled ->
        // fall back to the id and current-load-time-ish defaults so an old or
        // hand-placed directory is still usable rather than hidden).
        fs::path meta_path = entry.path() / "batch.json";
        std::ifstream meta_in(meta_path);
        if (meta_in.good()) {
            try {
                std::ostringstream meta_ss;
                meta_ss << meta_in.rdbuf();
                common_json meta = common_json::parse(meta_ss.str());
                b.name                    = meta.value("name", b.id);
                b.created                 = meta.value("created", b.created);
                b.resolution_default      = meta.value("resolution", 512);
                b.caption_dropout_default = meta.value("caption_dropout", 0.1f);
                if (meta.contains("jobs") && meta["jobs"].is_array()) {
                    for (auto & j : meta["jobs"]) {
                        if (j.is_string()) { b.jobs.insert(j.get<std::string>()); }
                    }
                }
            } catch (const std::exception & e) {
                LOG_WRN("diffusion-train: failed to parse %s: %s\n", meta_path.string().c_str(), e.what());
            }
        }

        // manifest.jsonl: one item per line.
        fs::path manifest_path = entry.path() / "manifest.jsonl";
        std::ifstream manifest_in(manifest_path);
        if (manifest_in.good()) {
            std::string line;
            while (std::getline(manifest_in, line)) {
                if (line.empty()) { continue; }
                try {
                    common_json j = common_json::parse(line);
                    diffusion_train_item item;
                    item.file   = j.value("file", std::string());
                    item.caption = j.value("caption", std::string());
                    item.width  = j.value("width", 0);
                    item.height = j.value("height", 0);
                    item.sha256 = j.value("sha256", std::string());
                    if (j.contains("references") && j["references"].is_array()) {
                        for (auto & r : j["references"]) {
                            if (r.is_string()) { item.references.push_back(r.get<std::string>()); }
                        }
                    }
                    if (!item.file.empty()) {
                        b.items.push_back(std::move(item));
                    }
                } catch (const std::exception & e) {
                    LOG_WRN("diffusion-train: skipping malformed manifest line in %s: %s\n",
                            manifest_path.string().c_str(), e.what());
                }
            }
        }

        batches_.push_back(std::move(b));
    }
    // Most-recently-created first, matching list()'s documented order.
    std::sort(batches_.begin(), batches_.end(),
        [](const diffusion_train_batch & a, const diffusion_train_batch & b) { return a.created > b.created; });
}

diffusion_train_batch * diffusion_train_store::find_(const std::string & id) {
    for (auto & b : batches_) {
        if (b.id == id) { return &b; }
    }
    return nullptr;
}

const diffusion_train_batch * diffusion_train_store::find_(const std::string & id) const {
    for (auto & b : batches_) {
        if (b.id == id) { return &b; }
    }
    return nullptr;
}

void diffusion_train_store::write_meta_(const diffusion_train_batch & b) const {
    common_json meta = {
        {"name", b.name},
        {"created", b.created},
        {"resolution", b.resolution_default},
        {"caption_dropout", b.caption_dropout_default},
        {"jobs", std::vector<std::string>(b.jobs.begin(), b.jobs.end())},
    };
    std::ofstream out(fs::path(batch_dir_(b.id)) / "batch.json", std::ios::trunc);
    out << meta.dump(2);
}

void diffusion_train_store::append_manifest_line_(const diffusion_train_batch & b, const diffusion_train_item & item) const {
    common_json j = {
        {"file", item.file},
        {"caption", item.caption},
        {"references", item.references},
        {"width", item.width},
        {"height", item.height},
        {"sha256", item.sha256},
    };
    std::ofstream out(fs::path(batch_dir_(b.id)) / "manifest.jsonl", std::ios::app);
    out << j.dump() << "\n";
}

std::string diffusion_train_store::create(const std::string & name, int resolution, float dropout) {
    std::lock_guard<std::mutex> lock(mtx_);

    diffusion_train_batch b;
    b.id                      = gen_batch_id();
    b.name                    = name.empty() ? b.id : name;
    b.created                 = now_unix();
    b.resolution_default      = resolution > 0 ? resolution : 512;
    b.caption_dropout_default = dropout;

    // fs_create_directory_with_parents() only creates directories UP TO the
    // last '/' in its argument (it never mkdir()s the final segment unless
    // the path ends in a separator) -- trailing slashes below are load-bearing.
    {
        std::error_code ec;
        fs::create_directories(fs::path(batch_dir_(b.id)) / "items", ec);
    }
    // Touch an empty manifest so a batch with zero items still has one on disk.
    std::ofstream(fs::path(batch_dir_(b.id)) / "manifest.jsonl", std::ios::app);
    write_meta_(b);

    batches_.insert(batches_.begin(), b); // most-recently-created first
    return b.id;
}

// Decode one base64 image (with an optional "data:...;base64," prefix
// stripped, matching /v1/images/edits) into a llama_image. Returns
// false with `err` set (naming `label`, e.g. "item 0") on any failure. The
// caller owns the returned image and must llama_image_free() it.
static bool decode_b64_image(const std::string & b64_in, const std::string & label,
                              struct llama_image & out, std::string & err) {
    std::string b64 = b64_in;
    auto marker = b64.find("base64,");
    if (marker != std::string::npos) {
        b64 = b64.substr(marker + 7);
    }
    // Cheap request-shape guard before paying for base64::decode's own
    // allocation (CRITICAL fix, Task 4 review) -- see MAX_B64_CHARS comment.
    if (b64.size() > MAX_B64_CHARS) {
        err = label + ": base64 payload exceeds the compressed-size limit";
        return false;
    }
    std::vector<uint8_t> bytes;
    try {
        std::string decoded = base64::decode(b64);
        bytes.assign(decoded.begin(), decoded.end());
    } catch (const std::exception &) {
        err = label + ": could not decode base64 image data";
        return false;
    }
    // Pre-decode dimension guard (CRITICAL fix, Task 4 review): reject an
    // oversized image from its header alone, before paying for the full
    // stbi_load allocation that llama_image_load_from_memory_channels
    // would otherwise make. This is deliberately best-effort -- if the
    // header can't be parsed here, fall through to the real decode below
    // (matching /v1/images/edits' decode-then-check pattern, which this
    // task was told to copy and not restructure) and let the existing
    // post-decode MAX_DECODED_BYTES check catch it there instead.
    int hdr_w = 0, hdr_h = 0;
    if (llama_image_info_from_memory(bytes.data(), bytes.size(), &hdr_w, &hdr_h)) {
        size_t est_decoded_bytes = (size_t) hdr_w * (size_t) hdr_h * 3; // channels is forced to 3 below
        if (est_decoded_bytes > MAX_DECODED_BYTES) {
            err = label + ": image exceeds the 32 MB decoded-size limit";
            return false;
        }
    }
    out = llama_image_load_from_memory_channels(bytes.data(), bytes.size(), 3);
    if (out.data == nullptr) {
        err = label + ": could not decode image data";
        return false;
    }
    return true;
}

void diffusion_train_store::set_token_counter(token_counter_t fn) {
    std::lock_guard<std::mutex> lock(mtx_);
    token_counter_ = std::move(fn);
}

int diffusion_train_store::append(const std::string & id, const common_json & items,
                                   std::string & err, std::vector<std::string> & warnings) {
    std::lock_guard<std::mutex> lock(mtx_);

    // Copied under the lock that guards it and called below with that lock
    // still held, which is why the installed counter must never BLOCK: it
    // try_locks the resident pipeline and answers "cannot count" rather than
    // waiting behind a render or a preprocessing pass. See set_token_counter.
    const token_counter_t counter = token_counter_;

    diffusion_train_batch * b = find_(id);
    if (b == nullptr) {
        err = "batch not found";
        return -1;
    }
    if (!items.is_array()) {
        err = "'items' must be an array";
        return -1;
    }
    if (items.size() > MAX_ITEMS_PER_REQUEST) {
        err = "at most " + std::to_string(MAX_ITEMS_PER_REQUEST) +
              " items are allowed per request (got " + std::to_string(items.size()) +
              "); call this endpoint again to append the rest";
        return -1;
    }
    if (b->items.size() + items.size() > MAX_ITEMS_PER_BATCH) {
        err = "batch would exceed the " + std::to_string(MAX_ITEMS_PER_BATCH) + "-item limit";
        return -1;
    }

    // Pass 1: validate + decode everything before writing anything, so a
    // failure partway through a multi-item request leaves the batch
    // untouched rather than half-appended.
    struct pending_item {
        struct llama_image image{0, 0, 0, LLAMA_PIXEL_FORMAT_UNKNOWN, nullptr};
        std::vector<struct llama_image> refs;
        std::string caption;
    };
    std::vector<pending_item> pending;
    auto free_pending = [&pending]() {
        for (auto & p : pending) {
            llama_image_free(&p.image);
            for (auto & r : p.refs) { llama_image_free(&r); }
        }
        pending.clear();
    };

    // Cumulative decoded-byte budget across this whole call (CRITICAL fix,
    // Task 4 review): checked as each image is decoded, not just once at the
    // end, so the request is refused BEFORE it would blow past the budget --
    // decoding stops at the item that crosses it rather than continuing
    // through the rest of the array first.
    size_t total_decoded_bytes = 0;
    auto check_request_budget = [&](const std::string & who, size_t added) -> bool {
        total_decoded_bytes += added;
        if (total_decoded_bytes > MAX_REQUEST_DECODED_BYTES) {
            err = who + ": cumulative decoded image size for this request exceeds " +
                  std::to_string(MAX_REQUEST_DECODED_BYTES / (1024 * 1024)) +
                  " MB; split remaining items into another call";
            return false;
        }
        return true;
    };

    for (size_t i = 0; i < items.size(); i++) {
        const std::string label = "item " + std::to_string(i);
        const auto & it = items[i];
        if (!it.is_object()) {
            err = label + ": must be an object";
            free_pending();
            return -1;
        }

        pending_item p;

        std::string image_b64 = it.value("image", std::string());
        if (image_b64.empty()) {
            err = label + ": 'image' is required";
            free_pending();
            return -1;
        }
        if (!decode_b64_image(image_b64, label, p.image, err)) {
            free_pending();
            return -1;
        }
        size_t decoded_bytes = (size_t) p.image.width * (size_t) p.image.height * (size_t) p.image.channels;
        if (decoded_bytes > MAX_DECODED_BYTES) {
            err = label + ": image exceeds the 32 MB decoded-size limit";
            llama_image_free(&p.image);
            free_pending();
            return -1;
        }
        if (!check_request_budget(label, decoded_bytes)) {
            llama_image_free(&p.image);
            free_pending();
            return -1;
        }
        int short_side = std::min(p.image.width, p.image.height);
        if (short_side < MIN_SHORT_SIDE) {
            err = label + ": image must be at least " + std::to_string(MIN_SHORT_SIDE) +
                  " px on the short side (got " + std::to_string(p.image.width) + "x" +
                  std::to_string(p.image.height) + ")";
            llama_image_free(&p.image);
            free_pending();
            return -1;
        }

        p.caption = it.value("caption", std::string());
        if (p.caption.empty()) {
            err = label + ": 'caption' is required";
            free_pending();
            return -1;
        }
        // TOKENS FIRST, CHARACTERS ONLY AS A FALLBACK. What the encoder
        // enforces is a token budget; characters are a proxy that is wrong by
        // an order of magnitude in either direction depending on the script.
        // The warning names WHICH unit answered so a caller can tell a measured
        // refusal from a guess.
        {
            int tokens = 0, budget = 0;
            if (counter && counter(p.caption, tokens, budget) && budget > 0) {
                if (tokens > budget) {
                    warnings.push_back(label + ": caption is " + std::to_string(tokens) +
                                       " tokens, over the text encoder's " + std::to_string(budget) +
                                       "-token budget; the tail will be truncated at encode time");
                }
            } else if (p.caption.size() > CAPTION_WARN_CHARS) {
                // WHY the fallback fired is not knowable here -- no Krea-2
                // pipeline resident, one resident but busy (the counter
                // try_locks and gives up rather than blocking this call), or a
                // vocab that would not load. Say what IS true: this is a
                // character count, not the encoder's budget.
                warnings.push_back(label + ": caption exceeds " + std::to_string(CAPTION_WARN_CHARS) +
                                   " characters; the text encoder's token budget could not be "
                                   "checked (no Krea-2 pipeline available to tokenize with), so "
                                   "this is a character heuristic and not a truncation warning");
            }
        }

        if (it.contains("references")) {
            const auto & refs_j = it["references"];
            if (!refs_j.is_array()) {
                err = label + ": 'references' must be an array";
                free_pending();
                return -1;
            }
            if (refs_j.size() > MAX_REFERENCES) {
                err = label + ": at most " + std::to_string(MAX_REFERENCES) + " references are allowed (got " +
                      std::to_string(refs_j.size()) + ")";
                free_pending();
                return -1;
            }
            for (size_t ri = 0; ri < refs_j.size(); ri++) {
                if (!refs_j[ri].is_string()) {
                    err = label + ": reference " + std::to_string(ri) + " must be a base64 string";
                    free_pending();
                    return -1;
                }
                struct llama_image rimg{0, 0, 0, LLAMA_PIXEL_FORMAT_UNKNOWN, nullptr};
                std::string ref_err;
                const std::string ref_label = label + " reference " + std::to_string(ri);
                if (!decode_b64_image(refs_j[ri].get<std::string>(), ref_label, rimg, ref_err)) {
                    err = ref_err;
                    free_pending();
                    return -1;
                }
                size_t ref_decoded_bytes = (size_t) rimg.width * (size_t) rimg.height * (size_t) rimg.channels;
                if (!check_request_budget(ref_label, ref_decoded_bytes)) {
                    llama_image_free(&rimg);
                    free_pending();
                    return -1;
                }
                p.refs.push_back(rimg);
            }
        }

        pending.push_back(std::move(p));
    }

    // Pass 2: everything validated -- write files + manifest lines, then
    // commit to the in-memory batch.
    fs::path items_dir = fs::path(batch_dir_(b->id)) / "items";
    {
        std::error_code ec;
        fs::create_directories(items_dir, ec);
    }

    for (size_t k = 0; k < pending.size(); k++) {
        pending_item & p = pending[k];
        size_t item_index = b->items.size();

        diffusion_train_item item;
        item.file   = std::to_string(item_index) + ".png";
        item.caption = p.caption;
        item.width  = p.image.width;
        item.height = p.image.height;

        std::string img_path = (items_dir / item.file).string();
        llama_image_save(img_path.c_str(), &p.image, LLAMA_IMAGE_FORMAT_PNG, 0);
        item.sha256 = sha256_hex(p.image.data, (size_t) p.image.width * p.image.height * p.image.channels);

        for (size_t ri = 0; ri < p.refs.size(); ri++) {
            std::string ref_file = std::to_string(item_index) + "_ref" + std::to_string(ri) + ".png";
            std::string ref_path = (items_dir / ref_file).string();
            llama_image_save(ref_path.c_str(), &p.refs[ri], LLAMA_IMAGE_FORMAT_PNG, 0);
            item.references.push_back(ref_file);
        }

        append_manifest_line_(*b, item);
        b->items.push_back(std::move(item));

        llama_image_free(&p.image);
        for (auto & r : p.refs) { llama_image_free(&r); }
    }

    return (int) b->items.size();
}

bool diffusion_train_store::get(const std::string & id, diffusion_train_batch & out) const {
    std::lock_guard<std::mutex> lock(mtx_);
    const diffusion_train_batch * b = find_(id);
    if (b == nullptr) { return false; }
    out = *b;
    return true;
}

std::vector<diffusion_train_batch> diffusion_train_store::list() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return batches_; // already most-recently-created first
}

bool diffusion_train_store::remove(const std::string & id, std::string & err) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = std::find_if(batches_.begin(), batches_.end(),
        [&id](const diffusion_train_batch & b) { return b.id == id; });
    if (it == batches_.end()) {
        err = "batch not found";
        return false;
    }
    if (!it->jobs.empty()) {
        err = "batch is in use by job(s): ";
        bool first = true;
        for (const auto & j : it->jobs) {
            if (!first) { err += ", "; }
            err += j;
            first = false;
        }
        return false;
    }
    std::error_code ec;
    fs::remove_all(batch_dir_(id), ec);
    batches_.erase(it);
    return true;
}

std::string diffusion_train_store::item_path(const diffusion_train_batch & batch, size_t i) const {
    if (i >= batch.items.size()) { return ""; }
    return (fs::path(batch_dir_(batch.id)) / "items" / batch.items[i].file).string();
}

// ────────────────────────────────────────────────────────────────────────
// server_diffusion_train_routes
// ────────────────────────────────────────────────────────────────────────

server_http_res_ptr server_diffusion_train_routes::make_error(const std::string & message, int status) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->data = safe_json_to_str(json{{"error", {
        {"message", message},
        {"type", status == 404 ? "not_found_error" : "invalid_request_error"},
        {"code", status == 404 ? "not_found" : "invalid_request"},
    }}});
    return res;
}

static json batch_summary_json(const diffusion_train_batch & b) {
    return json{
        {"id", b.id},
        {"name", b.name},
        {"created", b.created},
        {"count", b.items.size()},
        {"ready", !b.items.empty()},
        {"resolution_default", b.resolution_default},
        {"caption_dropout_default", b.caption_dropout_default},
    };
}

static json batch_detail_json(const diffusion_train_batch & b) {
    json out = batch_summary_json(b);

    // Dimension histogram: group items by (width, height).
    std::map<std::pair<int,int>, int> hist;
    for (const auto & it : b.items) {
        hist[{it.width, it.height}]++;
    }
    json dims = json::array();
    for (const auto & kv : hist) {
        dims.push_back(json{{"width", kv.first.first}, {"height", kv.first.second}, {"count", kv.second}});
    }
    out["dimensions"] = dims;

    json jobs = json::array();
    for (const auto & j : b.jobs) { jobs.push_back(j); }
    out["jobs"] = jobs;

    return out;
}

// ────────────────────────────────────────────────────────────────────────
// Training jobs (Task 6): exclusivity latch, JSON, state.json
// ────────────────────────────────────────────────────────────────────────

const char * diffusion_train_status_to_string(diffusion_train_job_status s) {
    switch (s) {
        case diffusion_train_job_status::PENDING:       return "pending";
        case diffusion_train_job_status::PREPROCESSING: return "preprocessing";
        case diffusion_train_job_status::TRAINING:      return "training";
        case diffusion_train_job_status::COMPLETED:     return "completed";
        case diffusion_train_job_status::FAILED:        return "failed";
        case diffusion_train_job_status::CANCELLED:     return "cancelled";
    }
    return "unknown";
}

static diffusion_train_job_status train_status_from_string(const std::string & s) {
    if (s == "preprocessing") { return diffusion_train_job_status::PREPROCESSING; }
    if (s == "training")      { return diffusion_train_job_status::TRAINING; }
    if (s == "completed")     { return diffusion_train_job_status::COMPLETED; }
    if (s == "failed")        { return diffusion_train_job_status::FAILED; }
    if (s == "cancelled")     { return diffusion_train_job_status::CANCELLED; }
    return diffusion_train_job_status::PENDING;
}

// THE exclusivity latch. One job at a time may hold it; `/v1/images/*` reads it
// through diffusion_train_active_job() and refuses with 503 while it is set.
namespace {
std::mutex   g_active_job_mtx;
std::string  g_active_job_id;
}

static void train_set_active_job(const std::string & id) {
    std::lock_guard<std::mutex> lk(g_active_job_mtx);
    g_active_job_id = id;
}

// Claim the latch for `id`. Returns "" on success, or the id of the job that
// already holds it. Test-and-set under one lock: two concurrent POSTs cannot
// both win.
std::string diffusion_train_try_claim_job(const std::string & id) {
    std::lock_guard<std::mutex> lk(g_active_job_mtx);
    if (!g_active_job_id.empty()) { return g_active_job_id; }
    g_active_job_id = id;
    return std::string();
}

static std::string train_try_claim_job(const std::string & id) {
    return diffusion_train_try_claim_job(id);
}

void diffusion_train_release_job(const std::string & id) {
    std::lock_guard<std::mutex> lk(g_active_job_mtx);
    if (g_active_job_id == id) { g_active_job_id.clear(); }
}

std::string diffusion_train_active_job() {
    std::lock_guard<std::mutex> lk(g_active_job_mtx);
    return g_active_job_id;
}


// ── THE INTERLOCK, READ FROM THE TRAINING SIDE ──────────────────────────────
//
// Training owns the whole GPU for its run, and so does a video render or a
// video model load. The video routes have refused under a running training job
// since the training API shipped; this is the direction that was missing --
// a job started mid-render allocated on top of the render, and the memory gate
// that is supposed to bound the job measured VRAM the render was about to use.
//
// Named, not counted: the caller is told what holds the device and what to poll.
// 409 rather than 503, matching the "a training job is already running" refusal
// a few lines below: the request is well-formed and the server is healthy, it
// simply conflicts with a state the caller can see and end.
static server_http_res_ptr train_video_busy_or_null() {
    std::string what;
    if (!video_generation_active(what)) { return nullptr; }
    // Built here rather than through make_error() so the code is
    // `video_in_progress` -- the exact mirror of the `training_in_progress` the
    // video routes answer with, and machine-detectable rather than lumped in
    // with every other invalid_request.
    auto res = std::make_unique<server_http_res>();
    res->status = 409;
    res->data = safe_json_to_str(json{{"error", {
        {"message", "the GPU is held by " + what + "; one GPU job runs at a time. Poll "
                    "GET /v1/videos/status for progress, or POST /v1/videos/cancel to stop "
                    "a render, then start this job again"},
        {"type",    "invalid_request_error"},
        {"code",    "video_in_progress"},
    }}});
    return res;
}

static json job_to_json(const diffusion_train_job & job) {
    const auto st = job.get_status();

    json out;
    out["id"]           = job.id;
    out["object"]       = "diffusion.training.job";
    out["batch"]        = job.batch_id;
    out["base_model"]   = job.base_model;
    out["output_name"]  = job.output_name;
    out["status"]       = diffusion_train_status_to_string(st);
    out["created"]      = job.created;
    out["started"]      = job.started_at.load();
    out["finished"]     = job.finished_at.load();
    out["step"]         = job.step.load();
    out["total_steps"]  = job.total_steps.load();
    out["epoch"]        = job.epoch.load();
    out["total_epochs"] = job.total_epochs.load();
    out["last_loss"]    = job.last_loss.load();
    out["last_lr"]      = job.last_lr.load();
    out["config"]       = job.config;

    if (st == diffusion_train_job_status::PREPROCESSING) {
        out["preprocess"] = json{
            {"done",  job.preprocess_done.load()},
            {"total", job.preprocess_total.load()},
        };
    }

    // ETA is measured from when STEPPING began, not from job creation:
    // preprocessing is a one-off whose cost says nothing about a step.
    double eta = -1.0;
    const int done  = job.step.load();
    const int total = job.total_steps.load();
    const int64_t t0 = job.training_started_at.load();
    if (st == diffusion_train_job_status::TRAINING && done > 0 && total > done && t0 > 0) {
        const double elapsed = (double) (now_unix() - t0);
        eta = elapsed / (double) done * (double) (total - done);
    }
    out["eta_seconds"] = eta;

    {
        std::lock_guard<std::mutex> lk(job.state_mtx);
        out["error"]       = job.error;
        out["output"]      = job.output_path;
        out["job_dir"]     = job.job_dir;
        json cps = json::array();
        for (const auto & c : job.checkpoints) { cps.push_back(c); }
        out["checkpoints"] = cps;
        out["training_backend"] = job.training_backend;
        if (job.telemetry.is_object()) { out["telemetry"] = job.telemetry; }
    }
    out["lora_pairs"] = job.lora_pairs.load();
    // The memory gate's arithmetic, from whichever gate ran most recently: the
    // request-time one publishes its lower bound (text_rows = 0, no refiner or
    // text-side term, since neither is knowable before preprocessing) as soon
    // as the job is accepted, and the worker's exact gate overwrites it with
    // the real geometry. `refiner_bytes` > 0 says the text-fusion refiner was
    // inside the training graph and was charged for, which only the worker's
    // gate can know.
    //
    // `gate_bucket` is the aspect bucket the charge was sized on -- the largest
    // of the job's buckets by image tokens -- and `modelled_bytes_min_bucket`
    // is what the smallest bucket would have cost. The second number is never
    // charged; it is here so "sized on the largest bucket" is observable rather
    // than asserted.
    if (job.gate_modelled_bytes.load() > 0) {
        out["memory_gate"] = json{
            {"modelled_bytes", job.gate_modelled_bytes.load()},
            {"refiner_bytes",  job.gate_refiner_bytes.load()},
            {"text_side_bytes", job.gate_text_side_bytes.load()},
            {"need_bytes",     job.gate_need_bytes.load()},
            {"gate_bucket",    json{{"w", job.gate_bucket_w.load()},
                                    {"h", job.gate_bucket_h.load()}}},
            {"modelled_bytes_min_bucket", job.gate_modelled_min_bucket_bytes.load()},
        };
    }
    return out;
}

// ── The caption TOKEN budget ────────────────────────────────────────────────
//
// The Krea-2 text path builds `[34 template tokens | caption | suffix]` and
// truncates the whole thing to KREA2_PROMPT_MAX_TOKENS + 34 = 546 tokens
// (src/llama-diffusion.cpp, `krea2_grounded_bounded_prompt` and the
// text-only path share the constant). What survives of the CAPTION is therefore
//
//   546 - 34 (prefix) - suffix_len
//
// and the suffix is tokenized here with the same vocab and the same
// parse_special=true the encoder uses, rather than assumed.
//
// The budget itself is NOT re-declared here. KREA2_PROMPT_MAX_TOKENS is
// exported by src/llama-diffusion-internal.h (included above) precisely so
// this file reads the one definition the encoder uses; the hand-copied 512 that
// used to sit here is exactly the drift that export prevents.
namespace {
const char * KREA2_TEMPLATE_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n";

// Tokenize with the two-pass grow that llama_tokenize's negative return
// asks for.
int train_count_tokens(const struct llama_vocab * vocab, const std::string & text,
                       bool parse_special) {
    if (!vocab) { return -1; }
    std::vector<llama_token> buf(std::max<size_t>(64, text.size()));
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                                buf.data(), (int32_t) buf.size(), false, parse_special);
    if (n < 0) {
        buf.resize((size_t) (-n));
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                                buf.data(), (int32_t) buf.size(), false, parse_special);
    }
    return n;
}
} // namespace

bool server_diffusion_train_routes::caption_token_count_(const std::string & caption,
                                                          int & tokens, int & budget) {
    if (diffusion_ctx == nullptr) { return false; }

    // NEVER BLOCK. This runs with the batch store's mutex held, and the
    // pipeline lock is held for minutes by a render or a preprocessing pass;
    // waiting for it would freeze the whole batch API. Not getting the lock is
    // "cannot answer", which the caller already knows how to handle.
    std::string encoder_path;
    {
        std::unique_lock<std::mutex> lk(diffusion_ctx->mtx, std::try_to_lock);
        if (!lk.owns_lock() || diffusion_ctx->ctx == nullptr) { return false; }
        if (!krea2_train_encoder_path(diffusion_ctx->ctx, encoder_path)) { return false; }
    }
    if (encoder_path.empty()) { return false; }

    std::lock_guard<std::mutex> lk(tok_mtx_);
    // ONE ATTEMPT PER FILE. `tok_path_` records the file that was TRIED, not
    // the one that succeeded, so a GGUF whose vocab will not load is not
    // re-opened for every caption in every append -- it falls back to
    // characters once and stays there until the resident encoder changes.
    if (tok_path_ != encoder_path) {
        if (tok_model_ != nullptr) { llama_model_free(tok_model_); }
        tok_model_  = nullptr;
        tok_budget_ = 0;
        tok_path_   = encoder_path;

        // VOCAB ONLY: no weights, no KV cache, no second copy of a 4 B encoder
        // in memory -- this needs the tokenizer and nothing else.
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        tok_model_ = llama_model_load_from_file(encoder_path.c_str(), mp);
        if (tok_model_ == nullptr) {
            LOG_WRN("%s: could not load a vocab from '%s'; caption warnings fall back to "
                    "characters\n", __func__, encoder_path.c_str());
            return false;
        }
        const int suffix_len =
            train_count_tokens(llama_model_get_vocab(tok_model_), KREA2_TEMPLATE_SUFFIX, true);
        if (suffix_len > 0) {
            tok_budget_ = KREA2_PROMPT_MAX_TOKENS - suffix_len;
        }
    }
    if (tok_model_ == nullptr || tok_budget_ <= 0) { return false; }

    const int n = train_count_tokens(llama_model_get_vocab(tok_model_), caption, false);
    if (n < 0) { return false; }
    tokens = n;
    budget = tok_budget_;
    return true;
}

void server_diffusion_train_routes::set_diffusion_ctx(struct server_diffusion_ctx * ctx) {
    diffusion_ctx = ctx;
    // Installed only now: before a pipeline exists there is nothing to ask, and
    // the store falls back to the character heuristic on its own.
    store.set_token_counter([this](const std::string & caption, int & tokens, int & budget) {
        return caption_token_count_(caption, tokens, budget);
    });
}

server_diffusion_train_routes::server_diffusion_train_routes(const std::string & models_dir)
    : store(models_dir), models_dir_(models_dir) {

    // Keep procedure discovery separate from job submission.  This endpoint is
    // deliberately read-only: clients can learn the supported recipe and its
    // tensor/provenance requirements without starting a GPU job.
    this->get_recipes = [this](const server_http_req & req) -> server_http_res_ptr {
        const json recipes = json::array({
            json{
                {"id", "krea2-lora"},
                {"model_families", json::array({"krea2-base", "krea2-turbo"})},
                {"status", "implemented"},
                {"endpoint", "/v1/diffusion/training/jobs"},
                {"procedure", json::array({
                    "Create a batch of image/caption pairs",
                    "Load a Krea-2 model with no LoRA merged",
                    "Run dry_run preprocessing and retain its plan.json",
                    "Launch the LoRA job with an explicit recipe",
                    "Evaluate the adapter against fixed controls before acceptance"
                })},
                {"defaults", {
                    {"rank", 32}, {"alpha", 32}, {"learning_rate", 0.0001},
                    {"batch_size", 4}, {"resolution", 512}, {"scope", "official"},
                    {"cache_mode", "fused"}, {"caption_dropout", 0.1}
                }},
                {"requirements", json::array({
                    "Krea-2 DiT GGUF, Qwen3-VL-4B text encoder, Qwen image VAE, and matching caches"
                })},
                {"encoder_compatibility", {
                    {"architecture", "qwen3_vl"},
                    {"hidden_size", 2560},
                    {"min_hidden_layers", 35},
                    {"capture_layers", json::array({1,4,7,10,13,16,19,22,25,28,31,34})},
                    {"tap_width", 30720},
                    {"tokenizer", "Qwen3-VL vocabulary and chat template"}
                }},
                {"encoder_replacement", json::array({
                    "Convert the complete HF Qwen3-VL checkpoint to GGUF, verify the compatibility fields, set LLAMA_KREA2_TEXT_ENCODER, regenerate tap caches, and compare fixed-seed outputs before deployment."
                })},
                {"limitations", json::array({
                    "This trains image LoRAs only; it does not train LTX-2.5 or replace the Qwen encoder."
                })}
            },
            json{
                {"id", "ltx2-lora"},
                {"model_families", json::array({"ltx-2.5"})},
                // This is a contract and capability declaration while the
                // upstream LTX-2 trainer is integrated.  Keeping it explicit
                // prevents clients from accidentally routing video jobs into
                // the image/Krea trainer.
                {"status", "planned"},
                {"endpoint", nullptr},
                {"procedure", json::array({
                    "Pin compatible LTX-2.5 checkpoint, encoder, VAE and trainer revisions",
                    "Register content-addressed clips, reference images and checkpoint frames",
                    "Validate latent frame positions and reject collisions before training",
                    "Run the upstream temporal LoRA trainer and persist checkpoint manifests",
                    "Validate tensor mapping and fixed-seed held-out renders before serving"
                })},
                {"requirements", json::array({
                    "Compatible LTX-2.5 PyTorch/GGUF model and Gemma-4 conditioning contract",
                    "Content-addressed video/reference/checkpoint-frame manifest",
                    "Upstream Lightricks LTX-2 trainer integration"
                })},
                {"validation", json::array({
                    "tiny single-subject overfit with finite gradients and nonzero adapter deltas",
                    "checkpoint resume equivalence and fixed-seed held-out comparison",
                    "start/middle/end keyframe conditioned generation"
                })},
                {"limitations", json::array({
                    "Planning contract only; no training endpoint is enabled yet",
                    "Do not submit LTX-2.5 to the Krea-2 image training endpoint."
                })}
            }
        });
        const std::string model = req.get_param("model");
        if (!model.empty()) {
            for (const auto & recipe : recipes) {
                if (recipe.at("id") == model) {
                    auto res = std::make_unique<server_http_res>();
                    res->status = 200;
                    res->data = safe_json_to_str(recipe);
                    return res;
                }
            }
            return make_error("training recipe not found: " + model, 404);
        }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(json{{"recipes", recipes}});
        return res;
    };

    // RESTART MARKING. A job whose state.json still says it was running cannot
    // be running -- this process just started -- so it is rewritten
    // `failed: server restarted` before anything can read it. Its checkpoints
    // are left on disk and stay listed: a half-trained adapter is the whole
    // point of checkpointing.
    load_jobs_from_disk_();

    // TEST HOOK. There is no way to observe the 409 / 503 exclusivity rules
    // without a 14 GB model and ten minutes of CPU training, so this registers
    // one job in the TRAINING state with no worker behind it and claims the
    // GPU for it. It is never persisted to disk.
    if (const char * e = getenv("LLAMA_TEST_FAKE_TRAINING_JOB")) {
        if (e[0] && strcmp(e, "0") != 0) {
            auto fake = std::make_shared<diffusion_train_job>();
            fake->id          = "job_fake_training";
            fake->created     = now_unix();
            fake->started_at  = now_unix();
            fake->output_name = "fake";
            fake->total_steps = 1;
            fake->sse         = std::make_shared<training_sse_queue>();
            fake->status.store((int) diffusion_train_job_status::TRAINING);
            // NO WORKER, so cancel cannot be cooperative for this one: see
            // diffusion_train_job::no_worker and post_job_cancel below.
            fake->no_worker = true;
            {
                std::lock_guard<std::mutex> lk(jobs_mtx_);
                jobs_.push_back(fake);
            }
            train_set_active_job(fake->id);
            LOG_WRN("%s: LLAMA_TEST_FAKE_TRAINING_JOB is set -- '%s' holds the GPU "
                    "and /v1/images/* will answer 503\n", __func__, fake->id.c_str());
        }
    }

    this->post_batches = [this](const server_http_req & req) -> server_http_res_ptr {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            return make_error(std::string("Invalid JSON: ") + e.what(), 400);
        }
        std::string type_err;
        std::string name;
        if (!req_str(body, "name", std::string(), name, type_err)) { return make_error(type_err, 400); }
        if (name.empty()) {
            return make_error("'name' is required", 400);
        }
        int resolution = 512;
        float dropout = 0.1f;
        if (body.contains("defaults") && body["defaults"].is_object()) {
            if (!req_int(body["defaults"], "resolution", 512, resolution, type_err) ||
                !req_float(body["defaults"], "caption_dropout", 0.1f, dropout, type_err)) {
                return make_error("'defaults." + type_err.substr(1), 400);
            }
        }
        // VALIDATED HERE WITH EXACTLY THE RULES THE JOB PATH ENFORCES. These
        // defaults are the fallbacks POST /jobs uses, so an unvalidated value
        // stored here is a 400 the caller only meets much later -- or, before
        // the job path read them at all, a resolution only dry runs could be
        // pointed at.
        if (resolution % 16 != 0) {
            return make_error("'defaults.resolution' must be a multiple of 16 (got " +
                              std::to_string(resolution) + ")", 400);
        }
        if (resolution < 64 || resolution > 2048) {
            return make_error("'defaults.resolution' must be between 64 and 2048 (got " +
                              std::to_string(resolution) + ")", 400);
        }
        if (dropout < 0.0f || dropout >= 1.0f) {
            return make_error("'defaults.caption_dropout' must be at least 0 and less than 1", 400);
        }
        std::string id = store.create(name, resolution, dropout);

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(json{{"id", id}});
        return res;
    };

    this->post_batch_items = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string id = req.get_param("id");
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            return make_error(std::string("Invalid JSON: ") + e.what(), 400);
        }
        if (!body.contains("items") || !body["items"].is_array()) {
            return make_error("'items' must be an array", 400);
        }

        std::string err;
        std::vector<std::string> warnings;
        int count = store.append(id, body["items"], err, warnings);
        if (count < 0) {
            return make_error(err, err == "batch not found" ? 404 : 400);
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(json{{"count", count}, {"warnings", warnings}});
        return res;
    };

    this->get_batch = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string id = req.get_param("id");
        diffusion_train_batch b;
        if (!store.get(id, b)) {
            return make_error("batch not found", 404);
        }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(batch_detail_json(b));
        return res;
    };

    this->get_batches = [this](const server_http_req &) -> server_http_res_ptr {
        json arr = json::array();
        for (const auto & b : store.list()) {
            arr.push_back(batch_summary_json(b));
        }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(json{{"batches", arr}});
        return res;
    };

    this->delete_batch = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string id = req.get_param("id");
        std::string err;
        if (!store.remove(id, err)) {
            return make_error(err, err == "batch not found" ? 404 : 400);
        }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(json{{"deleted", true}, {"id", id}});
        return res;
    };

    // POST /v1/diffusion/training/jobs
    //
    // Task 5 ships the PREPROCESSING half only. `"dry_run": true` runs the
    // latent + fused-text caches against the resident model and answers with
    // the manifest; anything else is refused rather than half-started, so a
    // caller can never be told a job began when no trainer exists yet.
    this->post_jobs = [this](const server_http_req & req) -> server_http_res_ptr {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            return make_error(std::string("Invalid JSON: ") + e.what(), 400);
        }

        std::string type_err;
        std::string batch_id, batch_id_alt;
        if (!req_str(body, "batch", std::string(), batch_id, type_err) ||
            !req_str(body, "batch_id", std::string(), batch_id_alt, type_err)) {
            return make_error(type_err, 400);
        }
        if (batch_id.empty()) { batch_id = batch_id_alt; }
        if (batch_id.empty()) {
            return make_error("'batch' is required", 400);
        }
        bool dry_run = false;
        if (!req_bool(body, "dry_run", false, dry_run, type_err)) { return make_error(type_err, 400); }
        if (!dry_run) {
            // The real thing. `dry_run` stays: it is the only way to inspect the
            // caches without paying for a training run.
            return start_job_(body, batch_id);
        }

        diffusion_train_batch b;
        if (!store.get(batch_id, b)) {
            return make_error("batch not found", 404);
        }
        if (b.items.empty()) {
            return make_error("batch has no items", 400);
        }

        int resolution = b.resolution_default, seed_i = 0;
        if (!req_int(body, "resolution", b.resolution_default, resolution, type_err) ||
            !req_int(body, "seed", 0, seed_i, type_err)) {
            return make_error(type_err, 400);
        }
        const uint32_t seed = (uint32_t) seed_i;

        // Weight-free, and deliberately BEFORE the model check: a typo in
        // `cache_mode` is a bad request whether or not a model happens to be
        // resident, and answering "no diffusion model is loaded" to it would
        // send the caller looking in the wrong place.
        diffusion_train_cache_mode cache_mode = diffusion_train_cache_mode::FUSED;
        if (body.contains("cache_mode")) {
            std::string cm;
            if (!req_str(body, "cache_mode", std::string(), cm, type_err)) {
                return make_error(type_err, 400);
            }
            if (!diffusion_train_cache_mode_parse(cm, cache_mode)) {
                return make_error("'cache_mode' must be 'fused' or 'taps', got '" + cm + "'", 400);
            }
        }

        // BEFORE the resident-model check: a render holding the device is true
        // whatever is loaded, and answering "no diffusion model is loaded" while
        // a video render owns the GPU sends the caller to fix the wrong thing.
        if (auto busy = train_video_busy_or_null()) { return busy; }

        if (!diffusion_ctx) {
            return make_error("no diffusion model is loaded", 400);
        }

        const std::string job_id  = "job_" + random_string();

        // A dry run holds the model lock for MINUTES. Without the latch it
        // would block /v1/images/* instead of refusing them, which is
        // indistinguishable from a hung server -- so it claims the GPU exactly
        // as a real job does, and gives it back on every exit path.
        if (const std::string holder = train_try_claim_job(job_id); !holder.empty()) {
            return make_error("a training job is already running: " + holder, 409);
        }
        struct dry_latch { ~dry_latch() { train_set_active_job(std::string()); } } dry_latch_guard;

        // The second read of the video latch; see start_job_ for why there are
        // two. The guard above hands the training latch back if this refuses.
        if (auto busy = train_video_busy_or_null()) { return busy; }

        // Hold the model lock for the whole of preprocessing: a swap_model()
        // partway through would free the VAE out from under the encoder.
        std::lock_guard<std::mutex> lk(diffusion_ctx->mtx);
        if (!diffusion_ctx->ctx) {
            return make_error("no diffusion model is loaded", 400);
        }

        const std::string job_dir = (fs::path(models_dir_) / "training" / "jobs" / job_id).string();

        diffusion_train_preprocess_result pp;
        std::string err;
        // `mtx` is held, so model_path / lora_path / lora_scale are legally
        // readable together here -- that triple IS the identity of the resident
        // weights, and the driver refuses a merged adapter rather than hashing a
        // file that does not describe them.
        if (!diffusion_train_preprocess(store, b, diffusion_ctx->ctx,
                                        diffusion_ctx->model_path,
                                        diffusion_ctx->lora_path, job_dir,
                                        resolution, seed, cache_mode, nullptr, pp, err)) {
            return make_error(err, 400);
        }

        json bucket_rows = json::array();
        for (const auto & bk : pp.buckets) {
            bucket_rows.push_back(json{{"w", bk.w}, {"h", bk.h}});
        }

        json cache = json::array();
        for (size_t i = 0; i < pp.latent_files.size(); i++) {
            // PER-ITEM, from the item's own bucket. Reporting pp.latent_elems
            // here would claim the square size for every item and disagree with
            // the file on disk for non-square buckets.
            const int bi = i < pp.item_buckets.size() ? pp.item_buckets[i] : 0;
            const diffusion_train_bucket bk = bi >= 0 && bi < (int) pp.buckets.size()
                ? pp.buckets[bi] : diffusion_train_bucket{pp.resolution, pp.resolution};
            const uint64_t lat_elems = 16ull * (uint64_t) (bk.h / 8) * (uint64_t) (bk.w / 8);
            json row{
                {"index",        (int) i},
                {"bucket",       bi},
                {"latent",       pp.latent_files[i]},
                {"latent_bytes", lat_elems * sizeof(float)},
                {"text",         pp.text_files[i]},
                {"text_rows",    pp.text_rows[i]},
                {"text_bytes",   (uint64_t) pp.text_dim * (uint64_t) pp.text_rows[i] * sizeof(float)},
            };
            if (i < pp.mask_files.size()) {
                row["mask"]       = pp.mask_files[i];
                row["mask_bytes"] = (uint64_t) pp.text_rows[i] * sizeof(float);
            }
            cache.push_back(row);
        }

        json out_json{
            {"id",                job_id},
            {"dry_run",           true},
            {"cache_mode",        diffusion_train_cache_mode_name(pp.cache_mode)},
            {"batch",             b.id},
            {"job_dir",           pp.job_dir},
            {"plan",              pp.plan_path},
            {"resolution",        pp.resolution},
            {"seed",              (uint64_t) seed},
            {"text_dim",          pp.text_dim},
            {"latent_elems",      pp.latent_elems},
            {"latent_encoding",   TRAIN_LATENT_ENCODING},
            {"image_preprocessing", pp.buckets.size() > 1 ? TRAIN_IMAGE_PREPROCESSING : "square-cover-v1"},
            {"buckets",           bucket_rows},
            {"max_text_rows",     pp.max_text_rows},
            {"empty_text",        pp.empty_text_file},
            {"empty_rows",        pp.empty_rows},
            {"empty_text_bytes",  (uint64_t) pp.text_dim * (uint64_t) pp.empty_rows * sizeof(float)},
            {"encode_model",        pp.encode_model},
            {"encode_model_sha256", pp.encode_model_sha256},
            {"items",             cache},
        };
        if (pp.cache_mode == diffusion_train_cache_mode::TAPS) {
            out_json["text_taps"]    = pp.text_taps;
            out_json["text_tap_dim"] = pp.text_tap_dim;
            out_json["empty_mask"]   = pp.empty_mask_file;
        }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(out_json);
        return res;
    };

    // GET /v1/diffusion/training/jobs
    this->get_jobs = [this](const server_http_req &) -> server_http_res_ptr {
        json arr = json::array();
        {
            std::lock_guard<std::mutex> lk(jobs_mtx_);
            for (auto it = jobs_.rbegin(); it != jobs_.rend(); ++it) {
                arr.push_back(job_to_json(**it));
            }
        }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(json{{"jobs", arr}});
        return res;
    };

    // GET /v1/diffusion/training/jobs/:id
    this->get_job = [this](const server_http_req & req) -> server_http_res_ptr {
        auto job = find_job_(req.get_param("id"));
        if (!job) { return make_error("training job not found", 404); }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(job_to_json(*job));
        return res;
    };

    // GET /v1/diffusion/training/jobs/:id/events -- SSE, `?seq=` resume, [DONE].
    // Deliberately the same shape (and the same queue type) as
    // get_finetuning_job_events at server-training.cpp:3854.
    this->get_job_events = [this](const server_http_req & req) -> server_http_res_ptr {
        auto job = find_job_(req.get_param("id"));
        if (!job) { return make_error("training job not found", 404); }
        auto sse = job->sse;
        if (!sse) { return make_error("no event stream available for this job", 400); }

        int64_t after_seq = -1;
        const std::string seq_str = req.get_param("seq");
        if (!seq_str.empty()) {
            try { after_seq = std::stoll(seq_str); } catch (...) { after_seq = -1; }
        }
        auto sub = sse->subscribe(after_seq);

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->content_type = "text/event-stream";
        res->headers["Cache-Control"] = "no-cache";
        res->headers["Connection"]    = "keep-alive";
        res->next = [sub](std::string & output) -> bool {
            int64_t seq = 0;
            std::string payload;
            if (sub->pop(seq, payload, 200)) {
                output = "data: " + payload + "\n\n";
                return true;
            }
            if (sub->is_done() && sub->empty()) {
                output = "data: [DONE]\n\n";
                return false;
            }
            output = ": keep-alive\n\n";
            return true;
        };
        return res;
    };

    // POST /v1/diffusion/training/jobs/:id/cancel -- cooperative, at the next
    // step boundary; the worker saves a checkpoint on its way out.
    this->post_job_cancel = [this](const server_http_req & req) -> server_http_res_ptr {
        auto job = find_job_(req.get_param("id"));
        if (!job) { return make_error("training job not found", 404); }
        const auto st = job->get_status();
        if (st != diffusion_train_job_status::PENDING &&
            st != diffusion_train_job_status::PREPROCESSING &&
            st != diffusion_train_job_status::TRAINING) {
            return make_error(std::string("training job '") + job->id + "' is not running (status: " +
                              diffusion_train_status_to_string(st) + ")", 400);
        }
        job->cancel.store(true);
        // A job with no worker behind it (the startup test hook) has nobody to
        // notice the flag, so the cancel would never complete and the GPU latch
        // would stay held for the life of the process. Finish it here instead.
        // `job_dir` is empty for that job, so write_state_ persists nothing --
        // the hook stays a memory-only row, as documented at its creation.
        if (job->no_worker) {
            finish_job_(job, diffusion_train_job_status::CANCELLED, "cancelled");
        }
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(job_to_json(*job));
        return res;
    };

    // DELETE /v1/diffusion/training/jobs/:id -- forget a TERMINAL job.
    //
    // What goes: the job row, its state.json and the whole job directory (the
    // latent/text caches, which are the bytes that matter -- a 512 px item is
    // 4 MB of latent plus its text stream), and the pin the job holds on its
    // batch, so a batch whose jobs have all been deleted becomes deletable.
    //
    // What stays: the adapters. They are in <models_dir>/gen/loras, they are
    // registered models a caller may already be rendering with, and outliving
    // the job that produced them is the entire point of writing them.
    this->delete_job = [this](const server_http_req & req) -> server_http_res_ptr {
        const std::string id = req.get_param("id");
        auto job = find_job_(id);
        if (!job) { return make_error("training job not found", 404); }

        const auto st = job->get_status();
        if (st == diffusion_train_job_status::PENDING ||
            st == diffusion_train_job_status::PREPROCESSING ||
            st == diffusion_train_job_status::TRAINING) {
            // 409, not 400: the request is well-formed and will succeed once
            // the job stops. Deleting a running job would pull the caches out
            // from under the worker mid-step.
            return make_error(std::string("training job '") + id + "' is " +
                              diffusion_train_status_to_string(st) +
                              "; cancel it first (POST /v1/diffusion/training/jobs/" + id +
                              "/cancel) and delete it once it is terminal", 409);
        }

        // TAKE THE DIRECTORY AWAY FROM THE JOB FIRST. `write_state_` reads
        // `job_dir` under this same lock and does nothing when it is empty, so
        // clearing it here means a `finish_job_` still in flight on the worker
        // thread -- terminal status is published BEFORE its final write_state_
        // -- cannot re-create the directory after this handler has removed it.
        // That race resurrected a deleted job at the next restart sweep.
        std::string job_dir;
        {
            std::lock_guard<std::mutex> lk(job->state_mtx);
            job_dir = job->job_dir;
            job->job_dir.clear();
        }
        // The batch pin FIRST: a job that ended in a previous process still
        // holds its pin in batch.json (finish_job_ never ran for it), and that
        // pin is what refuses DELETE /batches/<id>.
        if (!job->batch_id.empty()) { store.remove_job(job->batch_id, job->id); }

        {
            std::lock_guard<std::mutex> lk(jobs_mtx_);
            for (size_t i = 0; i < jobs_.size(); i++) {
                if (jobs_[i]->id == id) { jobs_.erase(jobs_.begin() + (long) i); break; }
            }
        }

        if (!job_dir.empty()) {
            // Confined to <models_dir>/training/jobs/<id>: job_dir is built
            // from models_dir_ and an id this server generated, but a
            // hand-edited state.json can carry any string, and this call
            // removes a directory tree.
            const fs::path root = fs::path(models_dir_) / "training" / "jobs";
            std::error_code ec;
            const fs::path dir = fs::weakly_canonical(fs::path(job_dir), ec);
            const fs::path canon_root = fs::weakly_canonical(root, ec);
            if (!ec && dir.parent_path() == canon_root && dir.filename() == id) {
                fs::remove_all(dir, ec);
                if (ec) {
                    // SAY SO. Answering `deleted: true` over a directory that
                    // is still there tells the caller their disk was freed and
                    // that the job is gone from restart -- and the restart
                    // sweep would read that state.json back.
                    LOG_ERR("%s: could not remove %s (%s)\n", __func__,
                            dir.string().c_str(), ec.message().c_str());
                    return make_error("training job '" + id + "' was forgotten, but its directory " +
                                      dir.string() + " could not be removed (" + ec.message() +
                                      "); remove it by hand", 500);
                }
            } else {
                LOG_WRN("%s: refusing to remove '%s': not <models_dir>/training/jobs/%s\n",
                        __func__, job_dir.c_str(), id.c_str());
            }
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str(json{{"deleted", true}, {"id", id}});
        return res;
    };
}

server_diffusion_train_routes::~server_diffusion_train_routes() {
    // Do not outlive the worker: it captures `this` (the store, the job list,
    // models_dir_). Ask it to stop at the next step boundary and wait.
    {
        std::lock_guard<std::mutex> lk(jobs_mtx_);
        for (auto & j : jobs_) { j->cancel.store(true); }
    }
    if (worker_.joinable()) { worker_.join(); }

    std::lock_guard<std::mutex> tlk(tok_mtx_);
    if (tok_model_ != nullptr) { llama_model_free(tok_model_); tok_model_ = nullptr; }
}


// ────────────────────────────────────────────────────────────────────────
// Preprocessing (Task 5): latent + fused-text caches
// ────────────────────────────────────────────────────────────────────────

std::string diffusion_train_bytes_sha256(const std::string & bytes) {
    return sha256_hex(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size());
}

bool diffusion_train_file_sha256(const std::string & path, std::string & out_hex, std::string & err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "could not open " + path; return false; }

    sha256_ctx c;
    sha256_init(c);
    std::vector<char> buf(1u << 20);
    while (f) {
        f.read(buf.data(), (std::streamsize) buf.size());
        const std::streamsize got = f.gcount();
        if (got > 0) sha256_update(c, (const uint8_t *) buf.data(), (size_t) got);
    }
    if (f.bad()) { err = "read error on " + path; return false; }

    uint8_t digest[32];
    sha256_final(c, digest);
    static const char * HEX = "0123456789abcdef";
    out_hex.clear();
    out_hex.reserve(64);
    for (int i = 0; i < 32; i++) {
        out_hex.push_back(HEX[digest[i] >> 4]);
        out_hex.push_back(HEX[digest[i] & 0xF]);
    }
    return true;
}

namespace {

// Write `n` floats to `path`. Returns false (err set) on any short write --
// a truncated cache file would otherwise be read back as a valid-looking
// stream of the wrong length.
bool write_f32(const std::string & path, const float * data, size_t n, std::string & err) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) { err = "could not open " + path + " for writing"; return false; }
    f.write((const char *) data, (std::streamsize) (n * sizeof(float)));
    f.flush();
    if (!f) { err = "short write to " + path; return false; }
    return true;
}

bool write_text_line(const std::string & path, const std::string & line, std::string & err) {
    std::ofstream f(path, std::ios::trunc);
    if (!f) { err = "could not open " + path + " for writing"; return false; }
    f << line << "\n";
    f.flush();
    if (!f) { err = "short write to " + path; return false; }
    return true;
}


} // namespace

bool diffusion_train_plan_buckets(
    const common_json & plan,
    std::vector<diffusion_train_bucket> & buckets,
    std::vector<int> & item_buckets,
    std::string & err
) {
    buckets.clear();
    item_buckets.clear();

    if (!plan.contains("resolution") || !plan["resolution"].is_number_integer()) {
        err = "plan.json has no integer 'resolution'";
        return false;
    }
    if (!plan.contains("items") || !plan["items"].is_array()) {
        err = "plan.json has no 'items' array";
        return false;
    }
    const int res = plan["resolution"].get<int>();
    const auto & items = plan["items"];

    // THE PRE-BUCKETING CACHE. No "buckets" key means a square single-bucket
    // plan, and it trains unchanged: one bucket, every item on it.
    if (!plan.contains("buckets")) {
        buckets.push_back(diffusion_train_bucket{res, res});
        item_buckets.assign(items.size(), 0);
        return true;
    }
    if (!plan["buckets"].is_array() || plan["buckets"].empty()) {
        err = "plan.json 'buckets' is present but is not a non-empty array";
        return false;
    }
    for (const auto & b : plan["buckets"]) {
        if (!b.is_object() || !b.contains("w") || !b.contains("h")) {
            err = "plan.json 'buckets' entry is not {w, h}";
            return false;
        }
        buckets.push_back(diffusion_train_bucket{b["w"].get<int>(), b["h"].get<int>()});
    }
    for (const auto & it : items) {
        // A bucketed plan whose item lost its index is NOT silently squared --
        // index 0 happens to be the square bucket, so defaulting would train
        // the wrong geometry on a portrait latent and never say so.
        if (!it.contains("bucket") || !it["bucket"].is_number_integer()) {
            err = "plan.json has 'buckets' but an item carries no integer 'bucket'";
            return false;
        }
        const int bi = it["bucket"].get<int>();
        if (bi < 0 || bi >= (int) buckets.size()) {
            err = "plan.json item bucket " + std::to_string(bi) + " is outside the "
                + std::to_string(buckets.size()) + "-bucket set";
            return false;
        }
        item_buckets.push_back(bi);
    }
    return true;
}

const char * diffusion_train_cache_mode_name(diffusion_train_cache_mode m) {
    return m == diffusion_train_cache_mode::TAPS ? "taps" : "fused";
}

bool diffusion_train_cache_mode_parse(const std::string & v, diffusion_train_cache_mode & out) {
    if (v == "fused") { out = diffusion_train_cache_mode::FUSED; return true; }
    if (v == "taps")  { out = diffusion_train_cache_mode::TAPS;  return true; }
    return false;
}

bool diffusion_train_preprocess(
    const diffusion_train_store & store,
    const diffusion_train_batch & batch,
    struct llama_diffusion_ctx * dctx,
    const std::string & base_model_path,
    const std::string & merged_lora_path,
    const std::string & job_dir,
    int resolution,
    uint32_t seed,
    diffusion_train_cache_mode cache_mode,
    const std::function<void(int, int)> & progress_cb,
    diffusion_train_preprocess_result & out,
    std::string & err
) {
    out = diffusion_train_preprocess_result();

    if (!dctx)                 { err = "no diffusion model is loaded"; return false; }
    if (batch.items.empty())   { err = "batch has no items"; return false; }
    if (resolution < 16 || resolution % 16 != 0) {
        err = "resolution must be a multiple of 16 and at least 16";
        return false;
    }
    // A merge-on-load LoRA makes the RESIDENT weights different from the file at
    // `base_model_path`, so plan.json's encode_model_sha256 would assert a
    // provenance nothing downstream could falsify -- and training on top of a
    // merged adapter is not a v1 use case. Refuse, naming the adapter.
    if (!merged_lora_path.empty()) {
        err = "the resident model has the LoRA '" + fs::path(merged_lora_path).filename().string()
            + "' merged into its weights, so the base model's sha256 would not describe what "
              "would be trained. Reload the model without a LoRA "
              "(POST /v1/diffusion/lora/unload) and preprocess again.";
        return false;
    }

    const bool taps_mode = (cache_mode == diffusion_train_cache_mode::TAPS);
    const std::string text_ext = taps_mode ? ".taps" : ".bin";

    // WHAT ACTUALLY BUILT THESE CACHES gets hashed -- and in taps mode that is
    // not the checkpoint. Taps are the text encoder's output; the DiT's
    // txtfusion weights never touch them, so hashing the checkpoint would
    // assert a provenance the cache does not have (and would re-impose the
    // same-checkpoint constraint by the back door). Hash the ENCODER instead:
    // that is the file a taps cache is actually tied to.
    //
    // RESOLVED BEFORE THE JOB DIRECTORIES EXIST, like every other pre-flight
    // refusal above it: a taps request against a non-krea2 resident used to
    // create job_dir/latents and job_dir/text and only then refuse, leaving two
    // empty directories behind for a request that never wrote a byte.
    std::string encode_src = base_model_path;
    if (taps_mode) {
        std::string enc_path;
        if (!krea2_train_encoder_path(dctx, enc_path) || enc_path.empty()) {
            err = "cache_mode 'taps' needs the resident pipeline's text encoder, but its path "
                  "is not known (is a Krea-2 bundle loaded?)";
            return false;
        }
        encode_src = enc_path;
    }

    // fs_create_directory_with_parents() only creates directories UP TO the
    // last '/', so every path here carries a trailing slash (same gotcha the
    // batch store works around).
    const fs::path root = fs::path(job_dir);
    {
        std::error_code ec;
        fs::create_directories(root / "latents", ec);
        fs::create_directories(root / "text", ec);
    }

    out.job_dir      = root.string();
    out.plan_path    = (root / "plan.json").string();
    out.resolution   = resolution;
    out.cache_mode   = cache_mode;
    // The SQUARE bucket's element count, retained as the reported/API alias.
    // It is not a maximum: the per-item check and memory gate use the item's
    // actual bucket, which may have more or fewer elements.
    out.latent_elems = 16 * (resolution / 8) * (resolution / 8);

    // The aspect bucket set requires res%128==0 to keep every legacy side
    // on the /16 patch grid. The public route still accepts all /16 resolutions:
    // unsupported sets fall back to a square, avoiding malformed partial patches.
    struct krea2_train_bucket bset[8];
    int n_bset = 0;
    const bool bucketed = krea2_train_buckets(resolution, bset, &n_bset) && n_bset > 0;
    if (bucketed) {
        for (int b = 0; b < n_bset; b++) {
            out.buckets.push_back(diffusion_train_bucket{bset[b].w, bset[b].h});
        }
    } else {
        out.buckets.push_back(diffusion_train_bucket{resolution, resolution});
    }

    if (!encode_src.empty()) {
        std::string sha_err;
        out.encode_model = fs::path(encode_src).filename().string();
        if (!diffusion_train_file_sha256(encode_src, out.encode_model_sha256, sha_err)) {
            err = "could not hash the encoding model: " + sha_err;
            return false;
        }
    }

    json items = json::array();

    for (size_t i = 0; i < batch.items.size(); i++) {
        const diffusion_train_item & it = batch.items[i];
        const std::string src = store.item_path(batch, i);

        // Force 3 channels: the fit + VAE path is packed RGB, and an RGBA PNG
        // read at its native channel count would be silently misread as RGB.
        struct llama_image img = llama_image_load_channels(src.c_str(), 3);
        if (!img.data) { err = "item " + std::to_string(i) + ": could not read " + src; return false; }

        std::vector<float> latent;
        std::string enc_err;
        int bucket = 0;
        int lat_res_w = resolution, lat_res_h = resolution;
        const bool ok = bucketed
            ? krea2_train_encode_image_bucket(dctx, img.data, img.width, img.height,
                                              resolution, latent, bucket,
                                              lat_res_w, lat_res_h, enc_err)
            : krea2_train_encode_image(dctx, img.data, img.width, img.height,
                                       resolution, latent, enc_err);
        llama_image_free(&img);
        if (!ok) { err = "item " + std::to_string(i) + ": " + enc_err; return false; }
        // The item's OWN bucket decides the expected size. Charging every item
        // the square count would reject every portrait latent.
        const int want_elems = 16 * (lat_res_h / 8) * (lat_res_w / 8);
        if ((int) latent.size() != want_elems) {
            err = "item " + std::to_string(i) + ": latent has " + std::to_string(latent.size())
                + " floats, expected " + std::to_string(want_elems);
            return false;
        }
        out.item_buckets.push_back(bucket);

        const std::string lat_rel  = "latents/" + std::to_string(i) + ".bin";
        const std::string lat_path = (root / lat_rel).string();
        if (!write_f32(lat_path, latent.data(), latent.size(), err)) return false;

        std::vector<float> text;
        std::vector<float> mask;
        int rows = 0;
        int taps = 0;
        const bool text_ok = taps_mode
            ? krea2_train_encode_caption_taps(dctx, it.caption.c_str(), text, rows, taps, mask, enc_err)
            : krea2_train_encode_caption(dctx, it.caption.c_str(), text, rows, enc_err);
        if (!text_ok) {
            err = "item " + std::to_string(i) + ": " + enc_err;
            return false;
        }
        const int dim = rows > 0 ? (int) (text.size() / (size_t) rows) : 0;
        if (dim <= 0) { err = "item " + std::to_string(i) + ": empty text stream"; return false; }
        if (out.text_dim == 0) {
            out.text_dim = dim;
            if (taps_mode) {
                out.text_taps    = taps;
                out.text_tap_dim = dim / taps;
            }
        } else if (out.text_dim != dim) {
            err = "item " + std::to_string(i) + ": text width changed from "
                + std::to_string(out.text_dim) + " to " + std::to_string(dim);
            return false;
        } else if (taps_mode && taps != out.text_taps) {
            err = "item " + std::to_string(i) + ": tap count changed from "
                + std::to_string(out.text_taps) + " to " + std::to_string(taps);
            return false;
        }

        const std::string txt_rel  = "text/" + std::to_string(i) + text_ext;
        const std::string txt_path = (root / txt_rel).string();
        if (!write_f32(txt_path, text.data(), text.size(), err)) return false;
        if (!write_text_line((root / ("text/" + std::to_string(i) + ".rows")).string(),
                             std::to_string(rows), err)) return false;

        // The mask is written ONLY in taps mode, and only because a taps
        // consumer fuses the rows itself and therefore needs the key-padding
        // mask the fuse would otherwise have been handed. It is all-ones today
        // (the interior-PAD layout is refused above); writing it anyway is what
        // lets a consumer read the mask instead of assuming its shape.
        std::string mask_rel, mask_path;
        if (taps_mode) {
            mask_rel  = "text/" + std::to_string(i) + ".mask";
            mask_path = (root / mask_rel).string();
            if (!write_f32(mask_path, mask.data(), mask.size(), err)) return false;
            out.mask_files.push_back(mask_path);
        }

        out.latent_files.push_back(lat_path);
        out.text_files.push_back(txt_path);
        out.text_rows.push_back(rows);
        out.max_text_rows = std::max(out.max_text_rows, rows);

        json item_json{
            {"index",        (int) i},
            {"source",       "items/" + it.file},
            {"caption",      it.caption},
            {"width",        it.width},
            {"height",       it.height},
            {"sha256",       it.sha256},
            {"latent",       lat_rel},
            {"latent_bytes", (uint64_t) latent.size() * sizeof(float)},
            // Which bucket this item's latent is shaped for. The shape itself
            // is buckets[bucket] -- [16, h/8, w/8] -- and is NOT repeated here,
            // so the two can never disagree.
            {"bucket",       bucket},
            {"text",         txt_rel},
            {"text_rows",    rows},
            {"text_bytes",   (uint64_t) text.size() * sizeof(float)},
        };
        if (taps_mode) {
            item_json["mask"]       = mask_rel;
            item_json["mask_bytes"] = (uint64_t) mask.size() * sizeof(float);
        }
        items.push_back(item_json);

        if (progress_cb) progress_cb((int) i + 1, (int) batch.items.size());
    }

    // The EMPTY prompt, cached the same way: caption dropout swaps it in, and a
    // model trained with it stays CFG-friendly. It is a real encode, not zeros
    // -- the chat template still contributes rows.
    {
        std::vector<float> text;
        std::vector<float> mask;
        int rows = 0;
        int taps = 0;
        std::string enc_err;
        const bool text_ok = taps_mode
            ? krea2_train_encode_caption_taps(dctx, "", text, rows, taps, mask, enc_err)
            : krea2_train_encode_caption(dctx, "", text, rows, enc_err);
        if (!text_ok) {
            err = "empty prompt: " + enc_err;
            return false;
        }
        const int dim = rows > 0 ? (int) (text.size() / (size_t) rows) : 0;
        if (dim != out.text_dim) {
            err = "empty prompt: text width " + std::to_string(dim)
                + " does not match the items' " + std::to_string(out.text_dim);
            return false;
        }
        const std::string p = (root / ("text/empty" + text_ext)).string();
        if (!write_f32(p, text.data(), text.size(), err)) return false;
        if (!write_text_line((root / "text/empty.rows").string(), std::to_string(rows), err)) return false;
        if (taps_mode) {
            const std::string mp = (root / "text/empty.mask").string();
            if (!write_f32(mp, mask.data(), mask.size(), err)) return false;
            out.empty_mask_file = mp;
        }
        out.empty_text_file = p;
        out.empty_rows      = rows;
        out.max_text_rows   = std::max(out.max_text_rows, rows);
    }

    // The resolved bucket set, in index order: an item's "bucket" is an index
    // into THIS array. A plan.json without the key at all is a pre-bucketing
    // cache -- see diffusion_train_plan_buckets().
    json bucket_json = json::array();
    for (const auto & b : out.buckets) {
        bucket_json.push_back(json{{"w", b.w}, {"h", b.h}});
    }

    json plan{
        {"cache_mode",        diffusion_train_cache_mode_name(cache_mode)},
        {"resolution",        resolution},
        {"seed",              (uint64_t) seed},
        {"text_dim",          out.text_dim},
        {"latent_elems",      out.latent_elems},
        {"latent_encoding",   TRAIN_LATENT_ENCODING},
        {"image_preprocessing", bucketed ? TRAIN_IMAGE_PREPROCESSING : "square-cover-v1"},
        {"max_text_rows",     out.max_text_rows},
        // In taps mode this names the TEXT ENCODER, not the checkpoint: see the
        // hashing block above and the field's comment in the header.
        {"encode_model",        out.encode_model},
        {"encode_model_sha256", out.encode_model_sha256},
        {"batch",             batch.id},
        {"empty_text",        "text/empty" + text_ext},
        {"empty_rows",        out.empty_rows},
        {"buckets",           bucket_json},
        {"items",             items},
    };
    if (taps_mode) {
        plan["text_taps"]    = out.text_taps;
        plan["text_tap_dim"] = out.text_tap_dim;
        plan["empty_mask"]   = "text/empty.mask";
    }
    std::ofstream pf(out.plan_path, std::ios::trunc);
    if (!pf) { err = "could not write " + out.plan_path; return false; }
    pf << plan.dump(2) << "\n";
    pf.flush();
    if (!pf) { err = "short write to " + out.plan_path; return false; }

    return true;
}


// ────────────────────────────────────────────────────────────────────────
// Training jobs (Task 6): store hooks, worker, request path
// ────────────────────────────────────────────────────────────────────────

bool diffusion_train_store::add_job(const std::string & batch_id, const std::string & job_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    diffusion_train_batch * b = find_(batch_id);
    if (b == nullptr) { return false; }
    b->jobs.insert(job_id);
    write_meta_(*b);
    return true;
}

void diffusion_train_store::remove_job(const std::string & batch_id, const std::string & job_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    diffusion_train_batch * b = find_(batch_id);
    if (b == nullptr) { return; }
    b->jobs.erase(job_id);
    write_meta_(*b);
}

// ── free memory for the refusal gate ────────────────────────────────────
//
// "the device" is the backend the trainer will actually load on: a GPU when one
// exists and force_cpu is off, host RAM otherwise. MemAvailable (not MemFree)
// is the kernel's own estimate of what is obtainable without swapping -- the
// same choice llama_video_diffusion_decode_budget_bytes makes, and for the
// same reason: MemFree would refuse runs this host can do.
// ── WHICH BUCKET THE MEMORY GATE CHARGES ────────────────────────────────────
//
// Aspect bucketing gave one job several training-graph shapes (one per bucket,
// all sharing one optimizer). The working set is decided by the LARGEST of
// them, because every shape is built and every shape runs: a gate sized on the
// mean -- or on whichever bucket happens to come first -- admits a job that
// fits its first shape and then aborts mid-training on a later one, after the
// whole preprocessing pass has been paid for.
//
// "Largest" is by IMAGE TOKENS, (w/16) * (h/16), which is what `seq` and
// therefore every term of the estimate is built from. The 384x688 bucket
// has 1032 tokens at res=512, exceeding the square's 1024. Derive the
// maximum from the actual plan/set; never substitute the square alias.
//
// The smallest is computed alongside purely so the gate can PUBLISH what the
// cheapest bucket would have cost. That number is never charged; it exists so
// a reader (and the unit test) can tell "charged the largest" apart from
// "charged a constant", which no single figure can show on its own.
//
// Ties break toward the earlier bucket, the same convention as
// krea2_train_pick_bucket.
struct train_gate_bucket { int w = 0; int h = 0; };

static void train_gate_pick_buckets(const std::vector<diffusion_train_bucket> & buckets,
                                    int resolution,
                                    train_gate_bucket & largest,
                                    train_gate_bucket & smallest) {
    // No bucket set (a pre-bucketing plan.json, or a resolution the set is not
    // defined for): the job is single-bucket square, and both ends are it.
    largest  = train_gate_bucket{resolution, resolution};
    smallest = largest;
    int64_t hi = -1, lo = -1;
    for (const auto & b : buckets) {
        if (b.w <= 0 || b.h <= 0) { continue; }
        const int64_t tok = (int64_t) (b.w / 16) * (int64_t) (b.h / 16);
        if (hi < 0 || tok > hi) { hi = tok; largest  = train_gate_bucket{b.w, b.h}; }
        if (lo < 0 || tok < lo) { lo = tok; smallest = train_gate_bucket{b.w, b.h}; }
    }
}

// The request-time form, which has no plan.json yet: derive the set the way
// preprocessing will (krea2_train_buckets), and fall back to the square when
// the resolution has no set -- exactly what preprocessing does.
static void train_gate_pick_buckets_for_resolution(int resolution,
                                                   train_gate_bucket & largest,
                                                   train_gate_bucket & smallest) {
    std::vector<diffusion_train_bucket> bs;
    krea2_train_bucket set[8];
    int n = 0;
    if (krea2_train_buckets(resolution, set, &n) && n > 0) {
        for (int i = 0; i < n; i++) { bs.push_back(diffusion_train_bucket{set[i].w, set[i].h}); }
    }
    train_gate_pick_buckets(bs, resolution, largest, smallest);
}

static size_t train_free_device_bytes(bool force_cpu, std::string & device_name) {
    if (!force_cpu) {
        if (ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
            size_t dfree = 0, dtotal = 0;
            ggml_backend_dev_memory(dev, &dfree, &dtotal);
            if (dfree > 0) {
                device_name = ggml_backend_dev_description(dev);
                return dfree;
            }
        }
    }
    device_name = "host RAM";
    size_t available = 0;
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                available = (size_t) kb * 1024ULL;
                break;
            }
        }
        fclose(f);
    }
    // No /proc: claim 8 GiB, which refuses anything but a toy geometry. Being
    // wrong in the refusing direction is the safe way to be wrong when the
    // machine cannot be seen.
    return available ? available : 8ULL * 1024 * 1024 * 1024;
}

// Is there a CUDA device this process could train on? `llama_dit_train_init`
// makes the authoritative call after the DiT is loaded (it reads the backend the
// context actually got); this is the cheap request-time version, so a job that
// cannot possibly get CUDA is refused with a 400 instead of a 202-then-FAILED.
// It asks the same registry the DiT loader picks from, so the two agree unless
// something takes the device between the request and the load.
static bool train_have_cuda_backend(std::string & name) {
    name.clear();
    // EVERY device, not just ggml_backend_dev_by_type()'s first GPU: a host can
    // register a non-CUDA GPU ahead of a CUDA one (this fleet has Vulkan and
    // ROCm boxes), and answering "no CUDA" because the first GPU is Vulkan
    // would refuse a job the machine can run. `name` reports the first GPU seen
    // so the refusal can say what the caller would have got instead.
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const char * reg_name = reg ? ggml_backend_reg_name(reg) : nullptr;
        if (!reg_name) { continue; }
        if (strncmp(reg_name, "CUDA", 4) == 0) { name = reg_name; return true; }
        if (name.empty()) { name = reg_name; }
    }
    return false;
}

static std::string bytes_gib(size_t b) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%.1f GiB", (double) b / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

// Do two paths name the same file on disk? fs::equivalent follows symlinks and
// resolves ".." / a relative registry path against a resident absolute one; it
// throws-free via the error_code overload and falls back to a lexical compare
// when either path cannot be stat'ed.
static bool train_same_file(const std::string & a, const std::string & b) {
    if (a == b) { return true; }
    std::error_code ec;
    const bool eq = fs::equivalent(a, b, ec);
    if (!ec) { return eq; }
    std::error_code ec2;
    const auto ca = fs::weakly_canonical(a, ec2);
    if (ec2) { return false; }
    std::error_code ec3;
    const auto cb = fs::weakly_canonical(b, ec3);
    if (ec3) { return false; }
    return ca == cb;
}

static bool read_f32_file(const std::string & path, size_t want_floats,
                          std::vector<float> & out, std::string & err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "could not open " + path; return false; }
    const size_t want_bytes = want_floats * sizeof(float);
    // EXACT SIZE, not "at least". Every caller's file is written to exactly the
    // length it asks for, so a file that is LONGER means the caller's idea of
    // the shape is wrong -- and reading a prefix of a latent trains on real
    // floats in the wrong arrangement, which nothing downstream can detect.
    // Since aspect bucketing this is reachable: a wrong bucket index would ask
    // for a smaller bucket's element count against a larger bucket's file.
    const std::streamoff have = f.tellg();
    if (have < 0 || (size_t) have != want_bytes) {
        err = "size mismatch on " + path + " (wanted " + std::to_string(want_bytes) +
              " bytes, file holds " + std::to_string(have < 0 ? 0 : (long long) have) + ")";
        return false;
    }
    f.seekg(0, std::ios::beg);
    out.resize(want_floats);
    f.read(reinterpret_cast<char *>(out.data()), (std::streamsize) want_bytes);
    if ((size_t) f.gcount() != want_bytes) {
        err = "short read on " + path + " (wanted " + std::to_string(want_bytes) + " bytes)";
        return false;
    }
    return true;
}

std::shared_ptr<diffusion_train_job> server_diffusion_train_routes::find_job_(const std::string & id) const {
    std::lock_guard<std::mutex> lk(jobs_mtx_);
    for (const auto & j : jobs_) {
        if (j->id == id) { return j; }
    }
    return nullptr;
}

void server_diffusion_train_routes::push_event_(diffusion_train_job & job,
                                                const json & ev, bool backlog) {
    if (!job.sse) { return; }
    json full = ev;
    full["seq"]     = job.next_event_seq();
    full["created"] = now_unix();
    full["job"]     = job.id;
    job.sse->push(full["seq"].get<int64_t>(), safe_json_to_str(full), backlog);
}

// CHECKPOINT PRUNING. Keep the newest `keep`, delete the files of the rest.
//
// The measured reason this exists: one adapter is `rank * ~13.5 MiB`
// (53,905,184 B at rank 4 and 431 MB at rank 32, measured on the 2026-09-06
// run and exactly linear in rank), so a
// 150-epoch job checkpointing every epoch writes ~64 GB. The request-time
// budget check refuses the extreme case; this bounds the ordinary one.
//
// `keep <= 0` keeps everything -- the caller asked for the whole history.
// The newest entry is never a candidate, and the job's FINAL adapter
// (<output_name>.gguf) is not in this list at all, so it is never touched.
// A file that cannot be removed is logged and dropped from the list anyway:
// the list is what the API reports, and reporting a checkpoint that has been
// superseded is worse than reporting one fewer.
void server_diffusion_train_routes::prune_checkpoints_(
        const std::shared_ptr<diffusion_train_job> & job, int keep) {
    if (keep <= 0) { return; }

    std::vector<std::string> doomed;
    {
        std::lock_guard<std::mutex> lk(job->state_mtx);
        if ((int) job->checkpoints.size() <= keep) { return; }
        const size_t n_drop = job->checkpoints.size() - (size_t) keep;
        doomed.assign(job->checkpoints.begin(), job->checkpoints.begin() + (long) n_drop);
        job->checkpoints.erase(job->checkpoints.begin(), job->checkpoints.begin() + (long) n_drop);
    }
    for (const auto & path : doomed) {
        // DEREGISTER FIRST. save_to() handed every checkpoint to add_model(),
        // so the registry advertises it in GET /v1/diffusion/models; deleting
        // the file without this leaves an entry a render can only discover is
        // gone by failing to load it.
        if (diffusion_routes) { diffusion_routes->remove_model(path); }
        std::error_code ec;
        fs::remove(path, ec);
        if (ec) {
            LOG_WRN("%s: could not remove superseded checkpoint %s (%s)\n",
                    __func__, path.c_str(), ec.message().c_str());
        } else {
            LOG_INF("%s: job '%s' pruned %s (keeping the newest %d)\n",
                    __func__, job->id.c_str(), path.c_str(), keep);
        }
        push_event_(*job, json{{"type", "checkpoint_pruned"}, {"path", path}});
    }
}

void server_diffusion_train_routes::write_state_(const diffusion_train_job & job) const {
    std::string dir;
    {
        std::lock_guard<std::mutex> lk(job.state_mtx);
        dir = job.job_dir;
    }
    if (dir.empty()) { return; }
    std::error_code ec;
    fs::create_directories(dir, ec);

    json st = job_to_json(job);
    const std::string tmp = (fs::path(dir) / "state.json.tmp").string();
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { return; }
        f << safe_json_to_str(st);
    }
    fs::rename(tmp, fs::path(dir) / "state.json", ec);
}

// RESTART MARKING. Every `<models_dir>/training/jobs/<id>/state.json` is read
// back; anything that still claims pending/preprocessing/training is rewritten
// `failed: server restarted`, because this process cannot be the one that was
// running it. Checkpoints are kept exactly as recorded -- the last one is a
// usable adapter and is the reason the sweep does not delete the job.
void server_diffusion_train_routes::load_jobs_from_disk_() {
    const std::string root = (fs::path(models_dir_) / "training" / "jobs").string();
    std::error_code ec;
    if (!fs::is_directory(root, ec)) { return; }

    std::vector<std::shared_ptr<diffusion_train_job>> loaded;
    for (const auto & entry : fs::directory_iterator(root, ec)) {
        if (ec) { break; }
        if (!entry.is_directory()) { continue; }
        const std::string state_path = (entry.path() / "state.json").string();
        if (!fs::is_regular_file(state_path)) { continue; }

        json st;
        try {
            std::ifstream f(state_path);
            std::ostringstream ss;
            ss << f.rdbuf();
            st = json::parse(ss.str());
        } catch (const std::exception & e) {
            LOG_WRN("%s: ignoring unreadable %s (%s)\n", __func__, state_path.c_str(), e.what());
            continue;
        }

        auto job = std::make_shared<diffusion_train_job>();
        job->id          = json_value(st, "id", entry.path().filename().string());
        job->batch_id    = json_value(st, "batch", std::string());
        job->base_model  = json_value(st, "base_model", std::string());
        job->output_name = json_value(st, "output_name", std::string());
        job->created     = json_value(st, "created", (int64_t) 0);
        job->started_at.store(json_value(st, "started", (int64_t) 0));
        job->finished_at.store(json_value(st, "finished", (int64_t) 0));
        job->step.store(json_value(st, "step", 0));
        job->total_steps.store(json_value(st, "total_steps", 0));
        job->epoch.store(json_value(st, "epoch", 0));
        job->total_epochs.store(json_value(st, "total_epochs", 0));
        job->last_loss.store(json_value(st, "last_loss", 0.0f));
        job->last_lr.store(json_value(st, "last_lr", 0.0f));
        if (st.contains("config")) { job->config = st["config"]; }
        // Older state files have no sample; do not invent a zero norm.
        if (st.contains("telemetry") && st["telemetry"].is_object()) {
            job->telemetry = st["telemetry"];
        }
        job->job_dir     = entry.path().string();
        job->output_path = json_value(st, "output", std::string());
        job->error       = json_value(st, "error", std::string());
        // WHAT ACTUALLY RAN, restored. These two are written by the worker so a
        // finished job's scope claim stays checkable -- "full" is 264 pairs on a
        // CUDA backend, "official" is 226. Not reading them back made every job
        // report 0 pairs on backend "" after a restart, which is the same as
        // not recording them at all.
        job->lora_pairs.store(json_value(st, "lora_pairs", 0));
        job->training_backend = json_value(st, "training_backend", std::string());
        if (st.contains("memory_gate") && st["memory_gate"].is_object()) {
            const auto & g = st["memory_gate"];
            job->gate_modelled_bytes.store(json_value(g, "modelled_bytes", (int64_t) 0));
            job->gate_refiner_bytes.store(json_value(g, "refiner_bytes", (int64_t) 0));
            job->gate_text_side_bytes.store(json_value(g, "text_side_bytes", (int64_t) 0));
            job->gate_need_bytes.store(json_value(g, "need_bytes", (int64_t) 0));
            job->gate_modelled_min_bucket_bytes.store(
                json_value(g, "modelled_bytes_min_bucket", (int64_t) 0));
            // A state.json written before aspect bucketing has no "gate_bucket";
            // it is left at 0x0 rather than back-filled with a guess, because
            // "we do not know which bucket that job charged" is the truth.
            if (g.contains("gate_bucket") && g["gate_bucket"].is_object()) {
                job->gate_bucket_w.store(json_value(g["gate_bucket"], "w", 0));
                job->gate_bucket_h.store(json_value(g["gate_bucket"], "h", 0));
            }
        }
        if (st.contains("checkpoints") && st["checkpoints"].is_array()) {
            for (const auto & c : st["checkpoints"]) {
                if (c.is_string()) { job->checkpoints.push_back(c.get<std::string>()); }
            }
        }

        auto status = train_status_from_string(json_value(st, "status", std::string("failed")));
        const bool was_running = status == diffusion_train_job_status::PENDING ||
                                 status == diffusion_train_job_status::PREPROCESSING ||
                                 status == diffusion_train_job_status::TRAINING;
        if (was_running) {
            status      = diffusion_train_job_status::FAILED;
            job->error  = "server restarted";
            job->finished_at.store(now_unix());
        }
        job->status.store((int) status);

        // A finished stream, so /events answers [DONE] immediately instead of
        // 400: the history is gone with the process, but the endpoint stays
        // well-formed for a client that reconnects to an old job.
        job->sse = std::make_shared<training_sse_queue>();
        job->sse->finish();

        loaded.push_back(job);
        if (was_running) {
            write_state_(*job);
            // AND GIVE THE BATCH BACK. finish_job_ does this for a job that ends
            // while the process lives; a job killed by a crash never reaches it,
            // and `jobs` is persisted in batch.json -- so without this the batch
            // is pinned forever by a job that is provably dead, and
            // DELETE /v1/diffusion/training/batches/<id> refuses for good.
            if (!job->batch_id.empty()) { store.remove_job(job->batch_id, job->id); }
            LOG_WRN("%s: job '%s' was running when the server stopped -- marked "
                    "'failed: server restarted' (%d checkpoint(s) kept)\n",
                    __func__, job->id.c_str(), (int) job->checkpoints.size());
        }
    }

    std::sort(loaded.begin(), loaded.end(),
              [](const std::shared_ptr<diffusion_train_job> & a,
                 const std::shared_ptr<diffusion_train_job> & b) { return a->created < b->created; });

    std::lock_guard<std::mutex> lk(jobs_mtx_);
    jobs_ = std::move(loaded);
}

void server_diffusion_train_routes::finish_job_(const std::shared_ptr<diffusion_train_job> & job,
                                                diffusion_train_job_status status,
                                                const std::string & error) {
    {
        std::lock_guard<std::mutex> lk(job->state_mtx);
        if (!error.empty()) { job->error = error; }
    }
    job->status.store((int) status);
    job->finished_at.store(now_unix());
    write_state_(*job);

    if (!job->batch_id.empty()) { store.remove_job(job->batch_id, job->id); }

    if (status == diffusion_train_job_status::FAILED) {
        push_event_(*job, json{{"type", "failed"}, {"reason", error}});
    } else if (status == diffusion_train_job_status::CANCELLED) {
        std::string last;
        {
            std::lock_guard<std::mutex> lk(job->state_mtx);
            if (!job->checkpoints.empty()) { last = job->checkpoints.back(); }
        }
        push_event_(*job, json{{"type", "cancelled"}, {"checkpoint", last}});
    }
    if (job->sse) { job->sse->finish(); }

    // Release the GPU last: /v1/images/* becomes answerable again only after the
    // job is fully recorded, so a client that sees a 200 there cannot then read
    // a job that still says "training".
    train_set_active_job(std::string());
}

// The worker thread. One per job, at most one job at a time (the exclusivity
// latch is already claimed by start_job_ before this is spawned).
//
//   preprocess (holding the model lock) -> trainer init -> step loop
//   -> per-epoch checkpoint -> final GGUF -> registry
//
// Every exit path goes through finish_job_, which releases the latch.
// EXCEPTION BARRIER. This is a bare std::thread: an escaping exception is
// std::terminate, which takes the whole server down -- LLM serving, the router,
// everything -- instead of failing one training job. std::bad_alloc from the
// per-step buffers, a nlohmann type error on a config reloaded from a
// hand-edited state.json and a throwing filesystem call are all reachable here.
void server_diffusion_train_routes::run_job_(const std::shared_ptr<diffusion_train_job> & job) {
    try {
        run_job_body_(job);
    } catch (const std::exception & e) {
        LOG_ERR("%s: job '%s' threw: %s\n", __func__, job->id.c_str(), e.what());
        finish_job_(job, diffusion_train_job_status::FAILED, e.what());
    } catch (...) {
        LOG_ERR("%s: job '%s' threw a non-std exception\n", __func__, job->id.c_str());
        finish_job_(job, diffusion_train_job_status::FAILED, "unknown error");
    }
}

void server_diffusion_train_routes::run_job_body_(const std::shared_ptr<diffusion_train_job> & job) {
    const json & cfg = job->config;

    const int      resolution = json_value(cfg, "resolution", 512);
    const int      rank       = json_value(cfg, "rank", 32);
    const float    alpha      = json_value(cfg, "alpha", (float) rank);
    const float    lr         = json_value(cfg, "learning_rate", 1e-4f);
    const int      accum      = json_value(cfg, "batch_size", 4);
    const float    dropout    = json_value(cfg, "caption_dropout", 0.1f);
    const uint32_t seed       = (uint32_t) json_value(cfg, "seed", 42);
    const int      ckpt_every = json_value(cfg, "checkpoint_every_epochs", 1);
    // How many epoch checkpoints stay on disk; see prune_checkpoints_.
    const int      ckpt_keep  = json_value(cfg, "checkpoint_keep", 3);
    const bool     force_cpu  = json_value(cfg, "force_cpu", false);
    const std::string scope   = json_value(cfg, "scope", std::string("official"));
    const int      total_steps = job->total_steps.load();
    // Validated at the request; a stored config can only hold a legal value, so
    // an unparseable one here means a hand-edited state file -- default rather
    // than fail, since FUSED is the conservative mode (it constrains more).
    diffusion_train_cache_mode cache_mode = diffusion_train_cache_mode::FUSED;
    diffusion_train_cache_mode_parse(json_value(cfg, "cache_mode", std::string("fused")), cache_mode);

    job->started_at.store(now_unix());

    // ── 1. preprocessing ────────────────────────────────────────────────
    diffusion_train_batch batch;
    if (!store.get(job->batch_id, batch)) {
        finish_job_(job, diffusion_train_job_status::FAILED, "batch not found");
        return;
    }
    job->preprocess_total.store((int) batch.items.size());
    job->status.store((int) diffusion_train_job_status::PREPROCESSING);
    write_state_(*job);

    diffusion_train_preprocess_result pp;
    std::string resident_path;   // the model that DID THE ENCODE, read under the lock
    {
        if (diffusion_ctx == nullptr) {
            finish_job_(job, diffusion_train_job_status::FAILED, "no diffusion model is loaded");
            return;
        }
        // The whole of preprocessing under the model lock, exactly as the dry-run
        // handler does: a concurrent swap_model() would free the VAE mid-encode.
        std::lock_guard<std::mutex> lk(diffusion_ctx->mtx);
        if (diffusion_ctx->ctx == nullptr) {
            finish_job_(job, diffusion_train_job_status::FAILED, "no diffusion model is loaded");
            return;
        }
        auto progress = [this, &job](int done, int total) {
            job->preprocess_done.store(done);
            job->preprocess_total.store(total);
            push_event_(*job, json{{"type", "preprocess"}, {"done", done}, {"total", total}});
        };
        std::string err;
        std::string job_dir;
        {
            std::lock_guard<std::mutex> slk(job->state_mtx);
            job_dir = job->job_dir;
        }
        resident_path = diffusion_ctx->model_path;
        if (!diffusion_train_preprocess(store, batch, diffusion_ctx->ctx,
                                        diffusion_ctx->model_path, diffusion_ctx->lora_path,
                                        job_dir, resolution, seed, cache_mode, progress, pp, err)) {
            finish_job_(job, diffusion_train_job_status::FAILED, err);
            return;
        }
    }
    if (job->cancel.load()) {
        finish_job_(job, diffusion_train_job_status::CANCELLED, "cancelled during preprocessing");
        return;
    }

    // THE EXACT MEMORY GATE. The request-time one could only use a lower bound;
    // now the padded text geometry is known, so this is the estimator's best
    // answer for the geometry this job will actually run -- but NOT the truth.
    // llama_dit_train_estimate_bytes documents its own caveat (see the
    // "Measured-vs-derived" note above KREA2_ATTN_LIVE_BUFFERS in
    // src/llama-diffusion-train.cpp): it is a first-principles derivation
    // of the graph, it came out ~15 % BELOW the one GPU measurement there is
    // (the GPU acceptance run for Krea-2 LoRA training)
    // 2026-09-05-krea2-resolved-arch-facts.md, "## LoRA training (2026-09-06)"
    // -> "### VRAM": 512^2, rank 32, 15 text rows, seq 1039 -- derived
    // 18.59 GiB against a measured ~21.97 GiB non-weight working set),
    // and the gap is presumed to be backend/allocator overhead the estimator
    // cannot see.
    //
    // THIS GATE IS THE LAST THING BETWEEN THE JOB AND AN OOM, and the two
    // failure modes are not symmetric: refusing a job that would have fit costs
    // one HTTP error, while admitting one that does not fit costs the whole
    // preprocessing pass and then aborts mid-training. So the margin below is
    // applied HERE, at the call site, and not inside the estimator, which stays
    // a clean derivation for every other caller (the request-time gate wants
    // the honest lower bound, and a padded number there would refuse work the
    // machine can do).
    {
        size_t base_bytes = 0;
        std::error_code sz_ec;
        const auto sz = fs::file_size(job->base_model, sz_ec);
        if (!sz_ec) { base_bytes = (size_t) sz; }

        // THE REFINER TERM, whenever the refiner is IN THE GRAPH.
        //
        // The condition is `cache_mode == taps`, NOT `scope == "full"`. What
        // puts the text-fusion refiner inside the training graph is the taps
        // cache: the trainer is handed `tp.text_taps = pp.text_taps` in taps
        // mode and fuses there (see the trainer setup below, and
        // dit_krea2_build_train_graph). `scope` only decides whether the
        // refiner's weights get LoRA pairs -- a taps + "official" job runs the
        // very same multi-gigabyte forward stage and must be charged for it.
        // Gating on scope charged that job nothing, which is exactly the OOM
        // this margin exists to prevent.
        //
        // Derived from the graph rather than guessed:
        //
        //   dit_build_krea2_refiner_stacked (src/llama-dit.cpp) runs
        //   2 LAYERWISE blocks over [tap_dim, n_taps, rows] -- i.e. n_taps
        //   times the token count, which is what makes this term matter --
        //   then a projector collapse, then 2 TOKEN blocks over
        //   [tap_dim, rows]. dit_build_krea2_refiner_block retains, per block,
        //   ~22 tensors the size of its input plus 4 at the SwiGLU hidden
        //   width (6912/2560 = 2.7x), so ~33 input-sized tensors; every one
        //   is live from forward until backward consumes it (a plain
        //   backward, no activation checkpointing), and backward's own
        //   gradients roughly double that. Attention inside the layerwise
        //   stage is n_taps x n_taps per token and negligible; the token
        //   stage's is rows x rows over the refiner's heads and is counted.
        //
        // n_taps and tap_dim come from what preprocessing ACTUALLY WROTE
        // (plan.json), not from constants: they are already in `pp`, and the
        // trainer is configured from the same pair. Only the refiner head
        // count is a constant here, because nothing in `pp` carries it.
        // Magnitude, for a reader deciding whether this matters: with the
        // shipped 12 x 2560 taps it is 17,571,840 B per text row plus
        // 320 * rows^2 -- 0.246 GiB at 15 rows, 9.02 GiB at the 546-row cap.
        // Deliberately an over-estimate at the margins (not every retained
        // tensor survives to the peak instant), which is the direction a
        // last-line gate wants.
        // WHICH BUCKET IS CHARGED. From `pp.buckets` -- the set preprocessing
        // actually wrote, so a pre-bucketing cache (one square bucket) and a
        // bucketed one are both handled by the same code -- taking the largest
        // by image tokens. See train_gate_pick_buckets above for why the mean
        // and the first bucket are both wrong here.
        train_gate_bucket gate_bucket{}, min_bucket{};
        train_gate_pick_buckets(pp.buckets, resolution, gate_bucket, min_bucket);

        size_t refiner_bytes = 0;
        if (cache_mode == diffusion_train_cache_mode::TAPS) {
            const size_t rows  = (size_t) std::max(0, pp.max_text_rows);
            const size_t taps  = (size_t) std::max(0, pp.text_taps);
            const size_t dim   = (size_t) std::max(0, pp.text_tap_dim);
            const size_t heads = 20;   // krea2 refiner_heads (src/llama-dit.cpp)
            const size_t nodes = 33, blocks_each = 2, fwd_plus_bwd = 2;
            const size_t layerwise = blocks_each * nodes * dim * taps * rows * sizeof(float);
            const size_t token_lin = blocks_each * nodes * dim * rows * sizeof(float);
            const size_t token_att = (blocks_each + 2) * heads * rows * rows * sizeof(float);
            refiner_bytes = fwd_plus_bwd * (layerwise + token_lin) + token_att;
        }

        // THE TEXT-SIDE LoRA TERM, scope "full" only.
        //
        // MEASURED, not theorised: the 2026-09-07 GPU acceptance run
        // (Krea-2 architecture specification,
        // "### llama_dit_train_estimate_bytes + the 1.25x margin --
        // verdict", and the same table in docs/krea2.md) ran four 300-step
        // rank-32 512^2 taps jobs at 24 text rows and weighed them:
        //
        //   taps + official  modelled 19.18 GiB  x1.25 = 23.98  measured 22.20  holds, 8.0 % clear
        //   taps + full      modelled 19.18 GiB  x1.25 = 23.98  measured 25.17  SHORT by 1.19 GiB
        //
        // Same modelled number for both, because nothing here charged for the
        // 38 text-side pairs `scope: "full"` adds. Their cost measured
        // +2.93 GiB (reproduced to 6 MiB across two checkpoints), and a job
        // admitted with 1.19 GiB less reserved than it uses is the mid-training
        // OOM this gate exists to prevent -- after the whole preprocessing pass
        // has been spent. A BIGGER FLAT MARGIN IS THE WRONG FIX: `official` is
        // already correct at 1.25x, so raising it would over-refuse the case
        // that works to pay for the case that does not, and it would not track
        // how the cost scales.
        //
        // Where the +2.93 GiB comes from, from the graph:
        //
        //   (a) The 38 pairs' own LoRA state. Sum of (in + out) over
        //       txtfusion.{layerwise,refiner}_blocks.*.{attn.*,mlp.*} (32),
        //       txtfusion.projector, tproj.1, tmlp.{0,2}, txtmlp.{1,3} is
        //       298,765 on the shipped checkpoint (read off the GGUF, the same
        //       way KREA2_LORA_IN_PLUS_OUT was for the official set). Each
        //       carries a parameter, an F32 gradient and AdamW m and v:
        //       298,765 * rank * 4 * 4 B = 0.143 GiB at rank 32. Small.
        //
        //   (b) THE MODULATION RETENTION, which is the bulk. `tmlp.*` and
        //       `tproj.1` produce `t_mod`, the shared 6*hidden AdaLN vector
        //       every one of the 28 blocks consumes (dit_build_krea2_block:
        //       prescale/preshift/pregate/postscale/postshift/postgate). Make
        //       them trainable and the gradient has to reach them THROUGH all
        //       28 blocks, so each block's four modulation MULTIPLIES -- the
        //       pre-scale mul, the post-scale mul, and the two gated residuals
        //       -- must keep their [hidden, seq] operand alive until backward
        //       and materialise a [hidden, seq] temporary there (ggml's mul
        //       backward multiplies by the other operand, then reduces).
        //       With `scope: "official"` none of that is retained: t_mod is a
        //       constant and those nodes are transient.
        //         28 blocks * 4 * 6144 * seq * 4 B = 2.686 GiB at seq 1048.
        //
        // (a) + (b) = 2.829 GiB against the measured 2.93 GiB -- 3.4 % low,
        // which the 1.25x margin then covers: it puts `need` at 27.5 GiB for
        // that run's `full` jobs against a measured 25.17 GiB working set
        // (9.3 % clear), while leaving `official` exactly where it was and
        // correct. Both measured points pass.
        size_t text_side_bytes = 0;
        if (scope == "full") {
            // Sum of (in + out) over the 38 text-side targets on the shipped
            // 28-block Krea-2 checkpoint (both Turbo and Base): see
            // dit_krea2_lora_target_text in src/llama-dit.cpp for the
            // enumeration this mirrors.
            const size_t TEXT_LORA_IN_PLUS_OUT = 298765;
            const size_t KREA2_BLOCKS  = 28;
            const size_t KREA2_HIDDEN  = 6144;
            const size_t MOD_MULS_PER_BLOCK = 4;   // pre-scale, post-scale, two gates
            // The GATE BUCKET's tokens, not the square's: this term is charged
            // on the same geometry as the estimator call below, so the two
            // cannot drift apart. Square is the largest bucket of the Krea-2
            // set, so this is identical to the pre-bucketing number there.
            const size_t img_tokens = (size_t) (gate_bucket.w / 16) * (size_t) (gate_bucket.h / 16);
            const size_t seq        = img_tokens + (size_t) std::max(0, pp.max_text_rows);
            const size_t lora_state = TEXT_LORA_IN_PLUS_OUT * (size_t) rank * 4u * sizeof(float);
            const size_t modulation = KREA2_BLOCKS * MOD_MULS_PER_BLOCK * KREA2_HIDDEN *
                                      seq * sizeof(float);
            text_side_bytes = lora_state + modulation;
        }

        // THE MARGIN. 1.25x, sized to cover the ~15 % measured residual on the
        // "official" scope with headroom rather than to fit it exactly: against
        // that single sample it predicts 23.2 GiB for a measured ~21.97 GiB,
        // 5.6 % clear. That sample is one 5-second nvidia-smi reading whose raw
        // series was not kept, so it is a floor to clear, not a calibration
        // target -- and a gate that clears it by 5 % rather than 0 % is the
        // whole point.
        //
        // scope "full" gets its own term instead of a bigger flat margin
        // (text_side_bytes, computed above): the 2026-09-07 acceptance run
        // found the flat 1.25x alone came up SHORT by 1.19 GiB for "full"
        // (modelled 19.18 GiB either way, measured 22.20 GiB for "official"
        // vs. 25.17 GiB for "full") because nothing charged for the 38 EXTRA
        // text-side LoRA pairs that scope "full" puts on the refiner edges.
        // text_side_bytes now covers exactly that +2.93 GiB (reproduced to
        // 6 MiB across two checkpoints), gated on scope == "full" the same way
        // refiner_bytes above is gated on cache_mode == TAPS. Raising the flat
        // margin instead would have over-refused every "official" job to pay
        // for a "full" one it doesn't apply to.
        // Experimental attention-only keeps the official working-set estimate
        // (including its larger LoRA state) until measured on real training.
        // It adds no text-side state; taps still pays the refiner term above.
        // Do not reduce the activation estimate or safety margin for this scope.
        const double MEMORY_GATE_MARGIN = 1.25;
        const size_t modelled = llama_dit_train_estimate_bytes_wh(
                                    gate_bucket.w, gate_bucket.h, rank, pp.max_text_rows) +
                                refiner_bytes + text_side_bytes;
        const size_t need = (size_t) (MEMORY_GATE_MARGIN * (double) modelled) + base_bytes;
        // NEVER CHARGED, only published: what the cheapest bucket would have
        // cost. One figure cannot show which bucket was charged -- this pair
        // can, and it is what the unit test pins.
        const size_t modelled_min = llama_dit_train_estimate_bytes_wh(
                                        min_bucket.w, min_bucket.h, rank, pp.max_text_rows);
        // PUBLISHED, so the gate's arithmetic is observable on a finished job
        // instead of only in a refusal message: GET /jobs/<id> reports
        // `memory_gate`, and a non-zero `refiner_bytes` there is what proves a
        // taps job was charged for the refiner stage.
        job->gate_modelled_bytes.store((int64_t) modelled);
        job->gate_bucket_w.store(gate_bucket.w);
        job->gate_bucket_h.store(gate_bucket.h);
        job->gate_modelled_min_bucket_bytes.store((int64_t) modelled_min);
        job->gate_refiner_bytes.store((int64_t) refiner_bytes);
        job->gate_text_side_bytes.store((int64_t) text_side_bytes);
        job->gate_need_bytes.store((int64_t) need);
        std::string device;
        const size_t have = train_free_device_bytes(force_cpu, device);
        if (need > have) {
            finish_job_(job, diffusion_train_job_status::FAILED,
                        "the training working set at resolution " + std::to_string(resolution) +
                        " (largest aspect bucket " + std::to_string(gate_bucket.w) + "x" +
                        std::to_string(gate_bucket.h) + ", rank " + std::to_string(rank) + ", " +
                        std::to_string(pp.max_text_rows) +
                        " text rows, cache_mode " + std::string(diffusion_train_cache_mode_name(cache_mode)) +
                        ", scope " + scope + ") plus the " + bytes_gib(base_bytes) +
                        " base model is estimated at " + bytes_gib(need) + " (a derived " +
                        bytes_gib(modelled) + " with the documented 1.25x safety margin, since the "
                        "estimate ran " + (text_side_bytes > 0 ? "23.8%" : "13.6%") +
                        " below the measured run" +
                        (text_side_bytes > 0
                             ? std::string(", including ") + bytes_gib(text_side_bytes) +
                               " for scope \"full\"'s 38 text-side LoRA pairs"
                             : std::string()) +
                        "), but only " + bytes_gib(have) +
                        " is free on " + device + "; lower 'resolution' or 'rank'");
            return;
        }
    }

    // ── 2. the trainer ──────────────────────────────────────────────────
    llama_dit_train_params tp = llama_dit_train_default_params();
    tp.rank            = rank;
    tp.alpha           = alpha;
    // TAPS MODE PUTS THE REFINER IN THE GRAPH. `pp.text_taps` is what
    // preprocessing actually captured (read off the checkpoint's refiner_taps,
    // not assumed to be 12), so the trainer and the caches agree by
    // construction; dit_krea2_build_train_graph refuses a count the trained
    // checkpoint's own refiner does not take.
    tp.scope           = scope.c_str();
    tp.text_taps       = (cache_mode == diffusion_train_cache_mode::TAPS) ? pp.text_taps : 0;
    tp.lr              = lr;
    tp.total_steps     = total_steps;
    // READ FROM THE CONFIG, NOT RECOMPUTED. start_job_ resolved this once and
    // wrote the RESULT into the config; deriving it again here would let the
    // two drift and would put the worker back to running a schedule the job's
    // own config does not report.
    //
    // The fallback is DEFENSIVE COMPATIBILITY, not a resume: a config written
    // before this field existed has no "warmup_steps", and load_jobs_from_disk_
    // marks an interrupted job FAILED rather than continuing it, so no job is
    // ever resumed through this path.
    tp.warmup_steps    = json_value(cfg, "warmup_steps", std::max(1, total_steps / 10));
    tp.accum           = accum;
    tp.resolution      = resolution;
    // The padded geometry is fixed BEFORE the first step and every caption is
    // padded to it (Task 3 concern 2). max_text_rows already accounts for the
    // empty prompt used by caption dropout.
    tp.text_rows       = pp.max_text_rows;
    tp.caption_dropout = dropout;
    tp.seed            = seed;
    tp.force_cpu       = force_cpu;

    // ── the bucket set the trainer builds its graphs from ───────────────
    // Read back from plan.json rather than from `pp`, so the trainer consumes
    // the SAME record preprocessing wrote and the pre-bucketing case (a
    // plan.json with no "buckets" key -> one square bucket, every item on it)
    // is handled by diffusion_train_plan_buckets rather than re-derived here.
    std::vector<diffusion_train_bucket> tbuckets;
    std::vector<int>                    item_buckets;
    {
        std::ifstream pf(pp.plan_path);
        common_json plan;
        std::string berr;
        bool ok = false;
        if (pf) {
            try {
                std::ostringstream pss;
                pss << pf.rdbuf();
                plan = common_json::parse(pss.str());
                ok = true;
            } catch (const std::exception & e) { berr = e.what(); }
        } else {
            berr = "could not open " + pp.plan_path;
        }
        if (ok && !diffusion_train_validate_latent_encoding(plan, berr)) {
            finish_job_(job, diffusion_train_job_status::FAILED, berr);
            return;
        }
        if (ok) { ok = diffusion_train_plan_buckets(plan, tbuckets, item_buckets, berr); }
        if (!ok) {
            finish_job_(job, diffusion_train_job_status::FAILED,
                        "could not resolve the aspect buckets from " + pp.plan_path + ": " + berr);
            return;
        }
        if (item_buckets.size() != pp.latent_files.size()) {
            finish_job_(job, diffusion_train_job_status::FAILED,
                        "plan.json describes " + std::to_string(item_buckets.size()) +
                        " items but " + std::to_string(pp.latent_files.size()) +
                        " latents were cached");
            return;
        }
    }
    std::vector<llama_dit_train_bucket> tp_buckets;
    tp_buckets.reserve(tbuckets.size());
    for (const diffusion_train_bucket & b : tbuckets) {
        tp_buckets.push_back(llama_dit_train_bucket{b.w, b.h});
    }
    tp.buckets   = tp_buckets.data();
    tp.n_buckets = (int) tp_buckets.size();

    // Unwind the trainer before run_job_ reports an exception and releases the
    // GPU latch. Normal exits reset explicitly before finish_job_ for the same
    // ordering: no new job may start while this trainer still owns resources.
    std::unique_ptr<llama_dit_train_ctx, decltype(&llama_dit_train_free)> trainer(
        llama_dit_train_init(job->base_model.c_str(), &tp), llama_dit_train_free);
    llama_dit_train_ctx * tc = trainer.get();
    if (tc == nullptr) {
        finish_job_(job, diffusion_train_job_status::FAILED,
                    "could not initialise the trainer on '" + job->base_model +
                    "' (see the server log for the reason)");
        return;
    }

    const int text_dim     = llama_dit_train_text_dim(tc);
    // NO SINGLE `latent_elems` HERE ANY MORE. Every latent read below is sized
    // from the ITEM's own bucket via llama_dit_train_latent_elems_bucket;
    // charging a portrait latent the square count is exactly the
    // "short read on latents/N.bin" this task exists to remove.

    // RECORD WHAT ACTUALLY RAN. The scope in `config` is the request; this is
    // the trainer's own answer, so a "full" claim can be checked against 264
    // pairs on a CUDA backend rather than taken on trust.
    job->lora_pairs.store(llama_dit_train_pair_count(tc));
    {
        const char * be = llama_dit_train_backend_name(tc);
        std::lock_guard<std::mutex> lk(job->state_mtx);
        job->training_backend = be ? be : "";
    }
    LOG_INF("%s: job '%s' training scope=%s pairs=%d backend=%s text=%s (dim %d)\n",
            __func__, job->id.c_str(), scope.c_str(), job->lora_pairs.load(),
            llama_dit_train_backend_name(tc) ? llama_dit_train_backend_name(tc) : "?",
            tp.text_taps > 0 ? "taps (refiner in-graph)" : "pre-fused", text_dim);

    // The text caches were written by the resident pipeline -- by the RESIDENT
    // CHECKPOINT's refiner in fused mode, by the resident TEXT ENCODER in taps
    // mode -- and the trainer's graph comes from `base_model`, which need not be
    // the same checkpoint. If the two widths disagree, every row read would be a
    // prefix of the cached row and the job would train on silently misaligned
    // conditioning. Fail loudly instead. (In taps mode this also catches a tap
    // COUNT mismatch, since the width is n_taps * refiner_dim.)
    if (pp.text_dim != text_dim) {
        trainer.reset();
        const std::string what = (cache_mode == diffusion_train_cache_mode::TAPS)
            ? "cached tap-stack width" : "cached fused-text width";
        finish_job_(job, diffusion_train_job_status::FAILED,
                    "the " + what + " (" + std::to_string(pp.text_dim) +
                    ") does not match the trainer's (" + std::to_string(text_dim) +
                    "); the caches were built with a different checkpoint than 'base_model'");
        return;
    }

    std::vector<float> empty_text;
    std::string err;
    if (!read_f32_file(pp.empty_text_file, (size_t) text_dim * (size_t) pp.empty_rows,
                       empty_text, err)) {
        trainer.reset();
        finish_job_(job, diffusion_train_job_status::FAILED, err);
        return;
    }

    const std::string lora_dir = (fs::path(models_dir_) / "gen" / "loras").string();
    std::error_code ec;
    fs::create_directories(lora_dir, ec);

    // PROVENANCE NAMES THE FILE THAT TRAINED, AND THE FILE THAT ENCODED.
    // In FUSED mode those are the SAME file: start_job_ refuses a `base_model`
    // that is not the resident checkpoint, because conditioning is built by the RESIDENT
    // checkpoint -- preprocessing caches the FUSED text, and fusion runs through
    // the DiT's per-checkpoint txtfusion weights -- so you must train against
    // the checkpoint you will render with. The two hashes are still emitted
    // under two names: `lora.base_model` is what the TRAINER loaded and
    // `lora.encoded_with` is what built the caches, and a future
    // cross-checkpoint mode would make them differ again -- and in TAPS mode
    // they already do: `lora.encoded_with` is then the TEXT ENCODER's hash, and
    // the sha reuse below is skipped because the two names no longer describe
    // the same file even when base_model IS the resident one. Hashing the resident file under the name
    // `lora.base_model` was the bug; when the two paths are the same file the
    // one hash is reused rather than recomputed over several GB.
    std::string base_sha;
    if (cache_mode == diffusion_train_cache_mode::FUSED && job->base_model == resident_path) {
        base_sha = pp.encode_model_sha256;   // same file, already hashed
    } else {
        std::string sha_err;
        if (!diffusion_train_file_sha256(job->base_model, base_sha, sha_err)) {
            trainer.reset();
            finish_job_(job, diffusion_train_job_status::FAILED,
                        "could not hash the trained model: " + sha_err);
            return;
        }
    }
    const std::string encode_sha = pp.encode_model_sha256;
    const char * extra_kv[] = {
        "lora.trained_by",   "llama",
        "lora.latent_encoding", TRAIN_LATENT_ENCODING,
        "lora.training_job",  job->id.c_str(),
        "lora.base_model",    base_sha.c_str(),      // the file the TRAINER loaded
        "lora.encoded_with",  encode_sha.c_str(),    // the file that built the caches
        nullptr
    };

    // Write to <path>.tmp and rename, the discipline write_state_ already uses:
    // a 54 MB GGUF written in place is a window in which the registry (or a
    // concurrent /v1/images request naming it) can see a truncated adapter, and
    // a crash mid-write leaves one permanently.
    auto save_to = [&](const std::string & path) -> bool {
        const std::string tmp = path + ".tmp";
        if (!llama_dit_train_save(tc, tmp.c_str(), job->output_name.c_str(), extra_kv)) {
            std::error_code rm_ec;
            fs::remove(tmp, rm_ec);
            return false;
        }
        std::error_code mv_ec;
        fs::rename(tmp, path, mv_ec);
        if (mv_ec) {
            LOG_ERR("%s: could not rename %s -> %s (%s)\n", __func__,
                    tmp.c_str(), path.c_str(), mv_ec.message().c_str());
            fs::remove(tmp, mv_ec);
            return false;
        }
        if (diffusion_routes) { diffusion_routes->add_model(path); }
        return true;
    };

    // ── 3. the step loop ────────────────────────────────────────────────
    //
    // ONE POPULATION. `total_epochs` was computed at request time from
    // `batch.items.size()`; what the loop actually cycles is the CACHED items,
    // and the two can differ -- items appended between the POST and the
    // preprocessing pass, or a batch re-read here. Reporting an epoch total
    // derived from a different population than the epochs being counted is how
    // `epoch` came to exceed `total_epochs`. Re-derive it from the population
    // the loop uses, with the same formula the request used.
    const int n_items        = (int) pp.latent_files.size();
    // ONE BUCKET PER STEP. llama_dit_train_step_bucket takes ONE bucket for
    // the whole accumulation window, so a window cannot straddle two geometries.
    // (The optimizer state itself is shared across buckets -- one context, one
    // set of AdamW moments -- so this is a shape constraint, not a semantic
    // one.) Each bucket rounds its own item count up to a whole number of
    // windows and an epoch is the sum, which is >= ceil(n_items/accum) whenever
    // more than one bucket is occupied.
    std::vector<std::vector<int>> by_bucket(tbuckets.size());
    for (int i = 0; i < n_items; i++) {
        by_bucket[(size_t) item_buckets[(size_t) i]].push_back(i);
    }
    int steps_per_epoch = 0;
    for (const std::vector<int> & v : by_bucket) {
        if (!v.empty()) { steps_per_epoch += ((int) v.size() + accum - 1) / accum; }
    }
    steps_per_epoch = std::max(1, steps_per_epoch);
    {
        std::string hist;
        for (size_t b = 0; b < by_bucket.size(); b++) {
            hist += (b ? ", " : "") + std::to_string(tbuckets[b].w) + "x" +
                    std::to_string(tbuckets[b].h) + ":" + std::to_string(by_bucket[b].size());
        }
        LOG_INF("%s: job '%s' bucket histogram [%s], %d steps/epoch\n",
                __func__, job->id.c_str(), hist.c_str(), steps_per_epoch);
    }
    const int total_epochs   = std::max(1, (total_steps + steps_per_epoch - 1) / steps_per_epoch);
    if (total_epochs != job->total_epochs.load()) {
        LOG_INF("%s: job '%s' total_epochs %d -> %d (%d cached items, batch_size %d)\n",
                __func__, job->id.c_str(), job->total_epochs.load(), total_epochs,
                n_items, accum);
        job->total_epochs.store(total_epochs);
    }
    job->status.store((int) diffusion_train_job_status::TRAINING);
    job->training_started_at.store(now_unix());
    write_state_(*job);

    // The epoch's schedule: (bucket, item index) pairs, rebuilt per epoch.
    // `order` holds a bucket's items consecutively; `step_bucket` says which
    // bucket each step's window belongs to.
    std::vector<int> order;
    std::vector<int> step_bucket;
    order.reserve((size_t) steps_per_epoch * (size_t) accum);
    step_bucket.reserve((size_t) steps_per_epoch);

    std::vector<std::vector<float>> lat_buf(accum), txt_buf(accum);
    std::vector<const float *>      lat_ptr(accum), txt_ptr(accum);
    std::vector<int>                rows_buf(accum);

    int  step_done = 0;
    int  epoch     = 0;
    bool failed    = false;
    std::string fail_reason;

    while (step_done < total_steps && !job->cancel.load() && !failed) {
        // Seeded per epoch, so the same seed and the same batch reproduce the
        // item order as well as the timestep/noise streams. The shuffle governs
        // the order WITHIN a bucket; the buckets themselves run in index order,
        // so a bucket's items are consecutive and the trainer switches graphs
        // once per bucket rather than once per step.
        std::mt19937 rng((uint32_t) (seed + (uint32_t) epoch));
        order.clear();
        step_bucket.clear();
        for (size_t b = 0; b < by_bucket.size(); b++) {
            std::vector<int> & v = by_bucket[b];
            if (v.empty()) { continue; }
            std::shuffle(v.begin(), v.end(), rng);
            const int n_steps_b = ((int) v.size() + accum - 1) / accum;
            for (int k = 0; k < n_steps_b; k++) {
                step_bucket.push_back((int) b);
                for (int j = 0; j < accum; j++) {
                    // The LAST window of a bucket wraps inside that bucket, so a
                    // short tail repeats items from its OWN bucket rather than
                    // pulling in another geometry.
                    order.push_back(v[(size_t) ((k * accum + j) % (int) v.size())]);
                }
            }
        }

        for (int k = 0; k < steps_per_epoch && step_done < total_steps; k++) {
            if (job->cancel.load()) { break; }

            // An epoch with no schedule at all (no cached items) would index
            // past the end below; stop rather than read out of bounds.
            if ((size_t) k >= step_bucket.size()) { break; }
            const int cur_bucket = step_bucket[(size_t) k];
            // The ITEM's own bucket decides how many floats its latent holds.
            const size_t cur_elems =
                (size_t) llama_dit_train_latent_elems_bucket(tc, cur_bucket);

            bool loaded = true;
            for (int j = 0; j < accum; j++) {
                const int idx = order[(size_t) (k * accum + j)];
                if (!read_f32_file(pp.latent_files[idx], cur_elems, lat_buf[j], err) ||
                    !read_f32_file(pp.text_files[idx],
                                   (size_t) text_dim * (size_t) pp.text_rows[idx], txt_buf[j], err)) {
                    loaded = false;
                    break;
                }
                lat_ptr[j]  = lat_buf[j].data();
                txt_ptr[j]  = txt_buf[j].data();
                rows_buf[j] = pp.text_rows[idx];
            }
            if (!loaded) { failed = true; fail_reason = err; break; }

            float loss = 0.0f;
            if (!llama_dit_train_step_bucket(tc, cur_bucket,
                                                  lat_ptr.data(), txt_ptr.data(), rows_buf.data(),
                                                  accum, empty_text.data(), pp.empty_rows, &loss)) {
                failed = true;
                fail_reason = "training step " + std::to_string(step_done + 1) +
                              " failed (non-finite loss, or a backend/allocation error)";
                break;
            }

            step_done++;
            job->step.store(step_done);
            job->last_loss.store(loss);
            job->last_lr.store(llama_dit_train_last_lr(tc));
            const json telemetry = {
                {"step",          step_done},
                {"grad_norm",     llama_dit_train_last_grad_norm(tc)},
                {"clip_coef",     llama_dit_train_last_clip_coef(tc)},
                {"clipped_steps", llama_dit_train_clipped_steps(tc)},
            };
            {
                std::lock_guard<std::mutex> lk(job->state_mtx);
                job->telemetry = telemetry;
            }
            push_event_(*job, json{
                {"type",        "step"},
                {"step",        step_done},
                {"total_steps", total_steps},
                {"loss",        loss},
                {"lr",          llama_dit_train_last_lr(tc)},
                // TELEMETRY, NOT A STOP CONDITION. The Krea-2 dither (issue
                // #34) is invisible to the loss: a run's output can already be
                // unrecoverable while its loss sits at the run minimum. These
                // are published so a signal that DOES detect it can be looked
                // for in real jobs, and nothing in the server acts on them.
                //
                // Read from the trainer's cached successful-step values rather
                // than recomputed here, so the number is the one that step
                // actually used and no second backend read is issued. This
                // branch runs only after a step returned true, so a failed step
                // publishes nothing at all.
                {"grad_norm",     telemetry["grad_norm"]},
                // The factor applied to THIS step's gradients (1.0 = untouched),
                // kept separate from the cumulative count below: "was this step
                // clipped, and how hard" and "how much of the run has been
                // clipping" are different questions.
                {"clip_coef",     telemetry["clip_coef"]},
                {"clipped_steps", telemetry["clipped_steps"]},
            // Steps are the high-volume event. They are retained for replay only
            // while the backlog is small; a long run keeps its epoch/checkpoint
            // history and streams the step tail live, the same bound
            // training_sse_queue documents for batch_done.
            }, step_done <= 1000);
        }

        if (failed || job->cancel.load()) { break; }

        // DERIVED FROM THE STEPS, not incremented. The last pass through this
        // loop is PARTIAL whenever total_steps is not a multiple of
        // steps_per_epoch; counting it as a whole epoch reported one more epoch
        // than the run has -- `epoch` could come out above `total_epochs`,
        // which is ceil(total_steps / steps_per_epoch) by the same arithmetic.
        // Written this way the two cannot disagree.
        epoch = (step_done + steps_per_epoch - 1) / steps_per_epoch;
        job->epoch.store(epoch);
        push_event_(*job, json{{"type", "epoch"}, {"epoch", epoch},
                               {"total_epochs", job->total_epochs.load()},
                               {"step", step_done}, {"loss", job->last_loss.load()}});

        if (ckpt_every > 0 && epoch % ckpt_every == 0 && step_done < total_steps) {
            const std::string cp = (fs::path(lora_dir) /
                                    (job->output_name + "-epoch-" + std::to_string(epoch) + ".gguf")).string();
            if (save_to(cp)) {
                {
                    std::lock_guard<std::mutex> lk(job->state_mtx);
                    job->checkpoints.push_back(cp);
                }
                push_event_(*job, json{{"type", "checkpoint"}, {"path", cp}, {"epoch", epoch}});
                prune_checkpoints_(job, ckpt_keep);
            } else {
                failed = true;
                fail_reason = "could not write the checkpoint " + cp;
            }
        }
        write_state_(*job);
    }

    // The final epoch's checkpoint is written after the loop so a run that ends
    // exactly on an epoch boundary still gets one -- the in-loop write is
    // skipped at the last step so the same file is not written twice.
    if (!failed && !job->cancel.load() && ckpt_every > 0 && epoch > 0 && epoch % ckpt_every == 0) {
        const std::string cp = (fs::path(lora_dir) /
                                (job->output_name + "-epoch-" + std::to_string(epoch) + ".gguf")).string();
        bool have = false;
        {
            std::lock_guard<std::mutex> lk(job->state_mtx);
            have = !job->checkpoints.empty() && job->checkpoints.back() == cp;
        }
        if (!have) {
            if (save_to(cp)) {
                {
                    std::lock_guard<std::mutex> lk(job->state_mtx);
                    job->checkpoints.push_back(cp);
                }
                push_event_(*job, json{{"type", "checkpoint"}, {"path", cp}, {"epoch", epoch}});
                prune_checkpoints_(job, ckpt_keep);
            } else {
                failed = true;
                fail_reason = "could not write the checkpoint " + cp;
            }
        }
    }

    // ── 4. terminal states ──────────────────────────────────────────────
    //
    // A REAL FAILURE OUTRANKS A CANCEL. Cancel is cooperative, so a cancel
    // arriving in the same window as a step failure used to win this race and
    // report CANCELLED -- which says the caller stopped a healthy run, not that
    // the run broke. Check `failed` first so the status names what actually
    // happened; the cancel is still recorded in the reason below.
    if (job->cancel.load() && !failed) {
        // Cancel is cooperative AND lossless: whatever has been learned so far
        // is written before the job ends.
        const std::string cp = (fs::path(lora_dir) /
                                (job->output_name + "-epoch-" + std::to_string(epoch + 1) + ".gguf")).string();
        if (step_done > 0 && save_to(cp)) {
            {
                std::lock_guard<std::mutex> lk(job->state_mtx);
                job->checkpoints.push_back(cp);
            }
            // Prune here too: this append is a checkpoint like any other, and
            // skipping it left `checkpoint_keep + 1` files behind on every
            // cancelled run.
            prune_checkpoints_(job, ckpt_keep);
        }
        trainer.reset();
        finish_job_(job, diffusion_train_job_status::CANCELLED, "cancelled at step " + std::to_string(step_done));
        return;
    }

    if (failed) {
        // Save before failing, unless the failure WAS the save. This is an
        // ATTEMPT, not a guarantee: after ANY failure inside the trainer's
        // accumulation window llama_dit_train_save refuses, because the
        // weights may be partially accumulated or partially updated and there
        // is no rollback. save_to returning false is therefore the EXPECTED
        // outcome for a training failure, and the earlier epoch checkpoints on
        // disk are left alone either way.
        if (job->cancel.load()) {
            fail_reason += " (a cancel arrived in the same window)";
        }
        if (step_done > 0 && fail_reason.rfind("could not write the checkpoint", 0) != 0) {
            const std::string cp = (fs::path(lora_dir) /
                                    (job->output_name + "-epoch-" + std::to_string(epoch + 1) + ".gguf")).string();
            if (save_to(cp)) {
                {
                    std::lock_guard<std::mutex> lk(job->state_mtx);
                    job->checkpoints.push_back(cp);
                }
                prune_checkpoints_(job, ckpt_keep);   // same reason as the cancel path
            }
        }
        trainer.reset();
        finish_job_(job, diffusion_train_job_status::FAILED, fail_reason);
        return;
    }

    const std::string final_path = (fs::path(lora_dir) / (job->output_name + ".gguf")).string();
    if (!save_to(final_path)) {
        trainer.reset();
        finish_job_(job, diffusion_train_job_status::FAILED, "could not write " + final_path);
        return;
    }
    trainer.reset();

    {
        std::lock_guard<std::mutex> lk(job->state_mtx);
        job->output_path = final_path;
    }
    push_event_(*job, json{{"type", "completed"}, {"path", final_path},
                           {"steps", step_done}, {"epochs", epoch}});
    finish_job_(job, diffusion_train_job_status::COMPLETED, std::string());
}

// POST /v1/diffusion/training/jobs (the real path).
//
// Everything is validated by NAME before anything is claimed or started, so a
// refusal can never leave a half-started job or a held GPU behind.
server_http_res_ptr server_diffusion_train_routes::start_job_(const json & body,
                                                              const std::string & batch_id) {
    // An unknown key is a 400, not a shrug -- the same rule /v1/images/generations
    // learned the hard way: a typo'd "learning_rat" that is silently dropped
    // trains at a learning rate the caller never asked for and cannot see.
    static const char * accepted[] = {
        "batch", "batch_id", "dry_run", "base_model", "output_name", "rank", "alpha",
        "learning_rate", "steps", "epochs", "batch_size", "resolution",
        "caption_dropout", "seed", "checkpoint_every_epochs", "checkpoint_keep",
        "scope", "force_cpu", "cache_mode", "warmup_steps",
    };
    for (const auto & kv : body.items()) {
        bool ok = false;
        for (const char * a : accepted) {
            if (kv.key() == a) { ok = true; break; }
        }
        if (!ok) {
            std::string list;
            for (const char * a : accepted) { list += (list.empty() ? "" : ", "); list += a; }
            return make_error("unknown field '" + kv.key() + "'; accepted fields are: " + list, 400);
        }
    }

    // EVERY SCALAR FIELD IS READ BY TYPE (see req_int/req_float/req_bool/req_str
    // at the top of this file). A wrong type is a 400 naming the field, not a
    // silent fall back to the default: `{"rank": "32"}` used to answer 202 and
    // train at whatever the default was.
    std::string type_err;
    std::string output_name;
    if (!req_str(body, "output_name", std::string(), output_name, type_err)) {
        return make_error(type_err, 400);
    }
    if (output_name.empty()) {
        return make_error("'output_name' is required (the adapter is written to "
                          "<models_dir>/gen/loras/<output_name>.gguf)", 400);
    }
    for (char c : output_name) {
        if (!(isalnum((unsigned char) c) || c == '-' || c == '_' || c == '.')) {
            return make_error("'output_name' may only contain letters, digits, '.', '_' and '-' "
                              "(it becomes a filename)", 400);
        }
    }
    if (output_name.front() == '.') {
        return make_error("'output_name' may not start with '.'", 400);
    }

    int rank = 32;
    if (!req_int(body, "rank", 32, rank, type_err)) { return make_error(type_err, 400); }
    if (rank < 1 || rank > 128) {
        return make_error("'rank' must be between 1 and 128 (got " + std::to_string(rank) + ")", 400);
    }
    float alpha = (float) rank;
    if (!req_float(body, "alpha", (float) rank, alpha, type_err)) { return make_error(type_err, 400); }
    if (!(alpha > 0.0f)) {
        return make_error("'alpha' must be greater than 0", 400);
    }
    float lr = 1e-4f;
    if (!req_float(body, "learning_rate", 1e-4f, lr, type_err)) { return make_error(type_err, 400); }
    if (!(lr > 0.0f) || lr > 1.0f) {
        return make_error("'learning_rate' must be greater than 0 and at most 1", 400);
    }
    // THE BATCH IS FETCHED HERE, BEFORE THE DEFAULTS ARE READ. A batch carries a
    // `defaults` block, the dry run honours it, and this path used to hard-code
    // 512 / 0.1 -- so a caller who dry-ran a 768 batch and then started it
    // trained at 512 and never saw a word about it. The batch's defaults are the
    // fallbacks on BOTH paths now.
    diffusion_train_batch batch;
    if (!store.get(batch_id, batch)) {
        return make_error("batch not found", 404);
    }
    if (batch.items.empty()) {
        return make_error("batch has no items", 400);
    }

    int resolution = batch.resolution_default;
    if (!req_int(body, "resolution", batch.resolution_default, resolution, type_err)) {
        return make_error(type_err, 400);
    }
    if (resolution % 16 != 0) {
        return make_error("'resolution' must be a multiple of 16 (got " +
                          std::to_string(resolution) + ")" +
                          (body.contains("resolution") ? ""
                             : " from batch '" + batch.id + "' defaults.resolution"), 400);
    }
    if (resolution < 64 || resolution > 2048) {
        return make_error("'resolution' must be between 64 and 2048 (got " +
                          std::to_string(resolution) + ")" +
                          (body.contains("resolution") ? ""
                             : " from batch '" + batch.id + "' defaults.resolution"), 400);
    }
    int accum = 4;
    if (!req_int(body, "batch_size", 4, accum, type_err)) { return make_error(type_err, 400); }
    if (accum < 1 || accum > 64) {
        return make_error("'batch_size' must be between 1 and 64 (got " +
                          std::to_string(accum) + ")", 400);
    }
    float dropout = batch.caption_dropout_default;
    if (!req_float(body, "caption_dropout", batch.caption_dropout_default, dropout, type_err)) {
        return make_error(type_err, 400);
    }
    if (dropout < 0.0f || dropout >= 1.0f) {
        return make_error("'caption_dropout' must be at least 0 and less than 1", 400);
    }
    // Default cadence is derived from the RUN LENGTH, not fixed at 1. A 150-epoch
    // job checkpointing every epoch writes ~64 GB (150 x 431 MB at rank 32),
    // which is a foot-gun on a full disk and was hit on the first real GPU run.
    // Ten checkpoints is enough history to fall back on for any run length.
    // Resolved below, once the epoch count is known.
    //
    // PRESENCE IS A SEPARATE BOOL, NOT AN IN-BAND SENTINEL. Using -1 to mean
    // "not given" collided with the legal negative values the validation is
    // there to refuse: any explicit negative clamped onto the sentinel, the
    // guard became unreachable, and `checkpoint_every_epochs: -5` was silently
    // replaced by the computed default instead of being refused.
    const bool ckpt_every_given = body.contains("checkpoint_every_epochs");
    int ckpt_every_req = 0;
    if (!req_int(body, "checkpoint_every_epochs", 0, ckpt_every_req, type_err)) {
        return make_error(type_err, 400);
    }
    if (ckpt_every_given && ckpt_every_req < 0) {
        return make_error("'checkpoint_every_epochs' must be 0 or more (0 disables "
                          "intermediate checkpoints); got " + std::to_string(ckpt_every_req), 400);
    }
    // HOW MANY OF THOSE CHECKPOINTS SURVIVE. Default 3: at rank 32 one adapter
    // is 431 MB (measured), so a 150-epoch job checkpointing every epoch would
    // otherwise leave ~64 GB on disk. 0 keeps every one, for a caller who
    // really does want the whole history.
    int ckpt_keep = 3;
    if (!req_int(body, "checkpoint_keep", 3, ckpt_keep, type_err)) {
        return make_error(type_err, 400);
    }
    if (ckpt_keep < 0) {
        return make_error("'checkpoint_keep' must be 0 or more (0 keeps every checkpoint); got " +
                          std::to_string(ckpt_keep), 400);
    }
    std::string scope;
    if (!req_str(body, "scope", std::string("official"), scope, type_err)) {
        return make_error(type_err, 400);
    }
    if (scope != "official" && scope != "full" && scope != "attention") {
        return make_error("'scope' must be \"official\", \"full\" or \"attention\", got '" + scope + "'", 400);
    }
    // Read here rather than at the memory gate below: the scope "full" backend
    // check needs it, and that check runs earlier.
    bool force_cpu = false;
    if (!req_bool(body, "force_cpu", false, force_cpu, type_err)) { return make_error(type_err, 400); }

    int seed = 42;
    if (!req_int(body, "seed", 42, seed, type_err)) { return make_error(type_err, 400); }

    const bool has_steps  = body.contains("steps");
    const bool has_epochs = body.contains("epochs");
    if (!has_steps && !has_epochs) {
        return make_error("'steps' or 'epochs' is required (steps wins if both are given)", 400);
    }
    int steps_req = 0, epochs_req = 0;
    if (!req_int(body, "steps", 0, steps_req, type_err))   { return make_error(type_err, 400); }
    if (!req_int(body, "epochs", 0, epochs_req, type_err)) { return make_error(type_err, 400); }
    if (has_steps && steps_req < 1) {
        return make_error("'steps' must be at least 1 (got " + std::to_string(steps_req) + ")", 400);
    }
    if (has_epochs && epochs_req < 1) {
        return make_error("'epochs' must be at least 1 (got " + std::to_string(epochs_req) + ")", 400);
    }

    const int n_items         = (int) batch.items.size();
    const int steps_per_epoch = std::max(1, (n_items + accum - 1) / accum);
    const int total_steps  = has_steps ? steps_req : epochs_req * steps_per_epoch;
    const int total_epochs = has_steps
        ? (total_steps + steps_per_epoch - 1) / steps_per_epoch
        : epochs_req;
    const int ckpt_every = ckpt_every_given ? ckpt_every_req
                                            : std::max(1, total_epochs / 10);

    // ── the learning-rate warmup ────────────────────────────────────────
    //
    // Was hardcoded to max(1, total_steps/10) in the worker with no field to
    // override it and nothing in the config to say so. That value SCALES WITH
    // total_steps, so two runs differing only in length also differed in LR
    // trajectory (525 steps warms over 52, 3136 over 313) and no record showed
    // it. See docs/krea2.md.
    //
    // PRESENCE IS A SEPARATE BOOL for the same reason checkpoint_every_epochs
    // uses one: 0 is a LEGAL, meaningful value here (no warmup at all), so it
    // cannot double as "not given".
    const bool warmup_given = body.contains("warmup_steps");
    int warmup_steps = 0;
    if (!req_int(body, "warmup_steps", 0, warmup_steps, type_err)) {
        return make_error(type_err, 400);
    }
    if (warmup_given) {
        if (warmup_steps < 0) {
            return make_error("'warmup_steps' must be 0 or more (0 disables warmup and holds the "
                              "learning rate at 'learning_rate' from the first step); got " +
                              std::to_string(warmup_steps), 400);
        }
        if (warmup_steps > total_steps) {
            return make_error("'warmup_steps' (" + std::to_string(warmup_steps) + ") exceeds the "
                              "job's " + std::to_string(total_steps) + " steps, so the learning "
                              "rate would never reach 'learning_rate'", 400);
        }
    } else {
        // THE HISTORICAL DEFAULT, kept so an existing caller's job is
        // unchanged by this field appearing -- but now written into the
        // config below, where a reader can see it.
        warmup_steps = std::max(1, total_steps / 10);
    }

    // Bound the bytes, naming them. An adapter is about `rank * 13.5 MiB` on the
    // krea2 official target set -- measured, not derived: 53 905 184 B at rank 4,
    // 431 MB at rank 32, exactly linear in rank. Treat it as a refusal gate, the
    // same standing the working-set estimate has.
    if (ckpt_every > 0) {
        const int    n_ckpt      = total_epochs / ckpt_every;
        const size_t ckpt_bytes  = (size_t) rank * 13ull * 1024 * 1024 + (size_t) rank * 512 * 1024;
        const size_t total_bytes = (size_t) n_ckpt * ckpt_bytes;
        const size_t budget      = 32ull * 1024 * 1024 * 1024;
        if (total_bytes > budget) {
            return make_error("this job would write " + std::to_string(n_ckpt) + " checkpoints (" +
                              std::to_string(total_epochs) + " epochs / checkpoint_every_epochs " +
                              std::to_string(ckpt_every) + ") of about " + bytes_gib(ckpt_bytes) +
                              " each at rank " + std::to_string(rank) + " = " + bytes_gib(total_bytes) +
                              ", over the " + bytes_gib(budget) + " checkpoint budget; raise "
                              "'checkpoint_every_epochs' or set it to 0", 400);
        }
    }

    // ── exclusivity ─────────────────────────────────────────────────────
    // Claimed HERE, test-and-set under one lock, before any expensive check:
    // two POSTs racing cannot both be told they started.
    //
    // The video path holds the GPU too, and its latch is not this one, so it is
    // asked TWICE. Once now, so a caller who is simply late gets the refusal
    // before anything is claimed; and once immediately after the claim below,
    // which is what actually closes the window -- the video routes claim their
    // own latch and only THEN read this one, so "claim mine, check theirs" on
    // both sides means a genuinely simultaneous pair both refuse. Both
    // refusing is safe; both proceeding is not.
    if (auto busy = train_video_busy_or_null()) { return busy; }

    const std::string job_id = "job_" + random_string();
    const std::string holder = train_try_claim_job(job_id);
    if (!holder.empty()) {
        return make_error("a training job is already running: " + holder +
                          " (one job holds the GPU at a time; POST /v1/diffusion/training/jobs/" +
                          holder + "/cancel to stop it)", 409);
    }
    // Anything below that refuses MUST give the GPU back.
    struct latch_guard {
        bool armed = true;
        ~latch_guard() { if (armed) { train_set_active_job(std::string()); } }
    } latch;

    // The second read -- see above. `latch` is armed, so returning here hands
    // the training latch straight back.
    if (auto busy = train_video_busy_or_null()) { return busy; }

    // ── the cache mode ──────────────────────────────────────────────────
    //
    // Read BEFORE the base-model block, because it decides whether that block's
    // same-checkpoint refusal applies at all.
    diffusion_train_cache_mode cache_mode = diffusion_train_cache_mode::FUSED;
    if (body.contains("cache_mode")) {
        std::string cm;
        if (!req_str(body, "cache_mode", std::string(), cm, type_err)) {
            return make_error(type_err, 400);
        }
        if (!diffusion_train_cache_mode_parse(cm, cache_mode)) {
            return make_error("'cache_mode' must be 'fused' or 'taps', got '" + cm + "'", 400);
        }
    }

    // ── scope "full": the two things it needs ───────────────────────────
    //
    // Checked HERE, at the request, and not left to the worker: both are known
    // before a single caption is encoded, so refusing now costs the caller
    // nothing, where refusing after preprocessing costs a full encode pass.
    if (scope == "full") {
        if (cache_mode != diffusion_train_cache_mode::TAPS) {
            return make_error("'scope' \"full\" trains the text-fusion layers, which only exist "
                              "in the training graph when the 12 Qwen3-VL taps are fused inside "
                              "it: use \"cache_mode\": \"taps\". With cache_mode 'fused' the text "
                              "arrives already fused, the txtfusion targets receive no gradient, "
                              "and the adapter would ship permanently-zero B matrices", 400);
        }
        std::string backend;
        if (force_cpu || !train_have_cuda_backend(backend)) {
            // NAME THE BACKEND, NOT THE SCOPE. This is not a policy: the
            // text-fusion backward contains an ADD into a permuted gradient
            // view, which ggml's CPU kernels refuse and CUDA computes exactly.
            const std::string got = force_cpu ? std::string("CPU (\"force_cpu\": true)")
                                              : (backend.empty() ? std::string("CPU") : backend);
            return make_error("'scope' \"full\" needs a CUDA training backend, and this job would "
                              "train on " + got + ": the text-fusion backward contains an ADD into "
                              "a permuted gradient view that the ggml CPU kernels refuse to run "
                              "(CUDA computes it exactly). Use \"scope\": \"official\" here, or run "
                              "the job on a CUDA host", 400);
        }
    }

    // ── the base model ──────────────────────────────────────────────────
    std::string base_model;
    if (!req_str(body, "base_model", std::string(), base_model, type_err)) {
        return make_error(type_err, 400);
    }
    std::string base_path;
    if (!base_model.empty()) {
        // THE REGISTRY FIRST, and this is not a nicety: the registry scans
        // models_dir RECURSIVELY, so the spec's own example id
        // ("krea2-base-q8_0.gguf") normally lives in a bundle SUBDIRECTORY and
        // `models_dir/<id>` does not exist. Resolving only by path refused every
        // id a caller can read off GET /v1/diffusion/models.
        bool resolved = false;
        if (diffusion_routes != nullptr) {
            diffusion_model_info info;
            if (diffusion_routes->get_registry().get_model(base_model, info)) {
                base_path = info.path;
                resolved  = true;
            }
        }
        if (!resolved) {
            base_path = fs::path(base_model).is_absolute()
                ? base_model
                : (fs::path(models_dir_) / base_model).string();
        }
        if (!fs::is_regular_file(base_path)) {
            return make_error("'base_model' names no registry model and no file: " + base_model +
                              " (GET /v1/diffusion/models lists the ids this server knows)", 400);
        }
    }

    // ── IN FUSED MODE, THE TRAINED CHECKPOINT MUST BE THE RESIDENT ONE ──
    //
    // Not a convenience check. A FUSED cache holds text the DiT's refiner has
    // already produced, and fusion is DiT-side: txtfusion.layerwise_blocks /
    // refiner_blocks / projector are PER-CHECKPOINT weights, and every one of
    // them differs between krea2-base and krea2-turbo. So a fused-mode job
    // whose `base_model` is not the resident file optimises the adapter against
    // the RESIDENT checkpoint's conditioning and then renders it under a
    // different checkpoint's -- a silent quality loss with no error anywhere.
    // The width check in the worker catches only a dimension change, never a
    // weight change.
    //
    // IN TAPS MODE IT DOES NOT APPLY. The cache then holds the PRE-fusion
    // encoder capture, produced by the Qwen3-VL text encoder that every krea2
    // checkpoint shares; fusion moves inside the training graph and runs with
    // the TRAINED checkpoint's own weights. Nothing checkpoint-specific is
    // baked into the cache, so there is nothing for this check to protect.
    {
        std::string resident;
        std::string merged_lora;
        if (diffusion_ctx != nullptr) {
            std::lock_guard<std::mutex> lk(diffusion_ctx->mtx);
            resident    = diffusion_ctx->model_path;
            merged_lora = diffusion_ctx->lora_path;
        }
        if (base_path.empty()) {
            // No `base_model`: the resident model IS the base, so it has to exist.
            if (resident.empty()) {
                return make_error("'base_model' is required when no diffusion model is loaded", 400);
            }
            if (!merged_lora.empty()) {
                return make_error("the resident model has a LoRA merged into its weights; "
                                  "reload it without one (POST /v1/diffusion/lora/unload) or name a "
                                  "clean file in 'base_model'", 400);
            }
            base_path = resident;
        } else if (cache_mode == diffusion_train_cache_mode::FUSED &&
                   !resident.empty() && !train_same_file(base_path, resident)) {
            // Named a DIFFERENT checkpoint than the one that will encode, in the
            // mode where that matters. Refuse.
            // (With nothing resident there is nothing to compare and nothing to
            // encode with either: that job fails in the worker on
            // "no diffusion model is loaded", which is the honest error.)
            return make_error("'base_model' must name the resident model in cache_mode 'fused': "
                              "the fused-text caches this job trains on are built by the RESIDENT "
                              "checkpoint's txtfusion weights, which differ per checkpoint, so an "
                              "adapter trained against one and rendered under another is silently "
                              "mis-conditioned. "
                              "Requested '" + base_path + "', resident is '" + resident +
                              "'; load the checkpoint you want to train "
                              "(POST /v1/diffusion/models/load), omit 'base_model', or use "
                              "cache_mode 'taps', whose caches are checkpoint-independent", 400);
        }
    }

    // ── the memory gate ─────────────────────────────────────────────────
    //
    // TWO GATES, because the padded text geometry is not known until
    // preprocessing has encoded every caption. This one runs at request time
    // and therefore uses text_rows = 0 -- a strict LOWER bound on the working
    // set, so it refuses only what cannot fit under ANY caption length. The
    // exact check runs in the worker with plan.json's max_text_rows.
    //
    // It used to assume the encoder's 546-row budget here, which refused a
    // legitimate 96 GiB-card job by 0.8 GiB when its real geometry was 15 rows.
    // A gate that turns away work the machine can do is worse than one that
    // lets a doomed job get as far as preprocessing.
    size_t base_bytes = 0;
    {
        std::error_code ec;
        const auto sz = fs::file_size(base_path, ec);
        if (!ec) { base_bytes = (size_t) sz; }
    }
    // THE LARGEST BUCKET, not the square by assumption and not the first.
    // Preprocessing has not run yet, so the set is re-derived here the same way
    // preprocessing will derive it; a resolution with no bucket set falls back
    // to the square, which is what preprocessing does too.
    train_gate_bucket gate_bucket{}, min_bucket{};
    train_gate_pick_buckets_for_resolution(resolution, gate_bucket, min_bucket);
    const size_t modelled     = llama_dit_train_estimate_bytes_wh(
                                    gate_bucket.w, gate_bucket.h, rank, 0);
    const size_t modelled_min = llama_dit_train_estimate_bytes_wh(
                                    min_bucket.w, min_bucket.h, rank, 0);
    const size_t need = modelled + base_bytes;
    std::string device;
    const size_t have = train_free_device_bytes(force_cpu, device);
    if (need > have) {
        return make_error("the training working set at resolution " + std::to_string(resolution) +
                          " (largest aspect bucket " + std::to_string(gate_bucket.w) + "x" +
                          std::to_string(gate_bucket.h) +
                          ", rank " + std::to_string(rank) + ") plus the " +
                          bytes_gib(base_bytes) + " base model is estimated at " + bytes_gib(need) +
                          " before any text conditioning, but only " + bytes_gib(have) +
                          " is free on " + device + "; lower 'resolution' or 'rank'", 400);
    }

    // ── the job ─────────────────────────────────────────────────────────
    auto job = std::make_shared<diffusion_train_job>();
    job->id          = job_id;
    job->batch_id    = batch_id;
    job->base_model  = base_path;
    job->output_name = output_name;
    job->created     = now_unix();
    job->sse         = std::make_shared<training_sse_queue>();
    job->total_steps.store(total_steps);
    job->total_epochs.store(total_epochs);
    job->job_dir     = (fs::path(models_dir_) / "training" / "jobs" / job_id).string();
    // The request-time gate's arithmetic, published on the accepted job. It is
    // a LOWER bound (text_rows = 0, no refiner or text-side term) and the
    // worker's exact gate overwrites all of it once preprocessing has fixed the
    // text geometry -- but the bucket it charged is already decided, and a job
    // that never reaches the worker would otherwise report no gate at all.
    job->gate_modelled_bytes.store((int64_t) modelled);
    job->gate_modelled_min_bucket_bytes.store((int64_t) modelled_min);
    job->gate_bucket_w.store(gate_bucket.w);
    job->gate_bucket_h.store(gate_bucket.h);
    job->gate_need_bytes.store((int64_t) need);

    json cfg;
    cfg["batch"]                   = batch_id;
    cfg["base_model"]              = base_path;
    cfg["output_name"]             = output_name;
    cfg["rank"]                    = rank;
    cfg["alpha"]                   = alpha;
    cfg["learning_rate"]           = lr;
    cfg["steps"]                   = total_steps;
    cfg["epochs"]                  = total_epochs;
    cfg["batch_size"]              = accum;
    cfg["resolution"]              = resolution;
    cfg["caption_dropout"]         = dropout;
    cfg["seed"]                    = seed;
    cfg["warmup_steps"]            = warmup_steps;
    cfg["checkpoint_every_epochs"] = ckpt_every;
    cfg["checkpoint_keep"]         = ckpt_keep;
    cfg["scope"]                   = scope;
    cfg["force_cpu"]               = force_cpu;
    cfg["cache_mode"]              = diffusion_train_cache_mode_name(cache_mode);
    // ── THE OPTIMIZER SETTINGS THIS JOB RUNS ────────────────────────────
    //
    // Response-only: a job's config used to name only the fields the API
    // accepts, so two runs could differ in beta2, in gradient precision, or in
    // build, and their records would be identical. Derived from
    // llama_dit_train_default_params(), which is what the worker starts
    // from, plus the resolved schedule.
    {
        const llama_dit_train_params dp = llama_dit_train_default_params();
        json eff;
        eff["warmup_steps"]  = warmup_steps;
        eff["beta1"]         = dp.beta1;
        eff["beta2"]         = dp.beta2;
        eff["eps"]           = dp.eps;
        eff["weight_decay"]  = dp.weight_decay;
        eff["max_grad_norm"] = dp.max_grad_norm;
        // THE REQUESTED POLICY, NOT THE RESOLVED DTYPE. "auto" defers to
        // LLAMA_GRAD_TYPE (ggml/src/ggml-opt.cpp:644) and only then to the
        // backend, so this field does NOT say which precision ran -- naming it
        // grad_type would have claimed exactly that.
        eff["grad_type_policy"] = dp.grad_type == LLAMA_DIT_TRAIN_GRAD_F32  ? "f32"
                                : dp.grad_type == LLAMA_DIT_TRAIN_GRAD_BF16 ? "bf16"
                                                                                 : "auto";
        eff["build"]         = llama_build_info();
        eff["latent_encoding"] = TRAIN_LATENT_ENCODING;
        cfg["effective"]     = eff;
    }
    job->config = cfg;

    std::error_code ec;
    fs::create_directories(job->job_dir, ec);
    write_state_(*job);
    store.add_job(batch_id, job_id);

    {
        std::lock_guard<std::mutex> lk(jobs_mtx_);
        jobs_.push_back(job);
    }

    // Exactly one worker exists at a time (the latch guarantees it), so the
    // previous one has already finished and only needs joining.
    if (worker_.joinable()) { worker_.join(); }
    worker_ = std::thread([this, job]() { run_job_(job); });

    latch.armed = false;   // the worker owns the latch from here

    auto res = std::make_unique<server_http_res>();
    res->status = 202;
    res->data = safe_json_to_str(json{{"id", job_id}, {"status", "pending"}});
    return res;
}
