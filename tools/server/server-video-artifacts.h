#pragma once

#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

// Local durable video outputs, the video side of server_image_artifacts.
//
// WHY IT EXISTS. A rendered clip used to live only in the browser tab that made
// it. The server wrote an mp4 to a temp file ONLY for `response_format=url`,
// and the web UI always asks for `b64_json`, so the gallery on any other
// machine (or after the browser's storage was cleared) held a record with
// nothing to play.
//
// DELIBERATELY SMALLER THAN THE IMAGE STORE. That one carries the whole
// generation record, a retention lifecycle and a database mirror, because image
// history is the durable source of truth for the Library. This holds ONE file
// per generation and nothing else: the record already lives in the generations
// table, and a second copy of it here would be a second thing to keep in step.
//
// PATHS ARE NEVER ACCEPTED FROM HTTP CALLERS. The id comes off the URL, so
// `valid_id` is the wall between a caller and the filesystem: anything that
// could traverse, name a directory, or be empty is refused before it reaches a
// filename.
class server_video_artifacts {
public:
    explicit server_video_artifacts(const std::string & directory);

    // Write (or replace) this generation's clip. False when the id is refused
    // or the write fails; never throws.
    bool save(const std::string & id, const std::vector<uint8_t> & mp4);
    bool save_png(const std::string & id, const std::string & png);
    bool read_png(const std::string & id, std::string & bytes) const;

    // Content versioning, for URLs the browser is allowed to cache.
    //
    // A checkpoint URL is served with "Cache-Control: immutable", which is only
    // HONEST if the URL changes when the bytes do. It did not: "Regenerate"
    // rewrote checkpoint.png under the same id, so the browser kept showing the
    // first render for up to a year -- while every API read returned the new
    // image (2026-09-25, "doesn't seem to be changing anything at all for me").
    // png_version() is an FNV-1a hash of the stored bytes; a client appends it
    // as a query param, so a regenerated checkpoint gets a NEW url and the
    // immutable claim stays true. Empty when there is no stored PNG.
    std::string png_version(const std::string & id) const;

    // Concatenate the given segment ids, in order, into one mp4 stored under
    // out_id in this store. Remuxes without re-encoding (ffmpeg concat
    // demuxer, stream copy). False when ffmpeg is unavailable, any segment is
    // missing, or the mux fails; never throws.
    bool concat(const std::vector<std::string> & segment_ids, const std::string & out_id, std::string & error) const;

    // Cached JPEG previews (see server-thumbnails.h): of the clip, and of the
    // checkpoint still. Built on first request or when the source is newer.
    bool thumbnail(const std::string & id, std::string & jpeg) const;
    bool checkpoint_thumbnail(const std::string & id, std::string & jpeg) const;

    // A token that changes whenever the clip is rewritten (mtime and size),
    // for thumbnail URLs the browser may cache as immutable. Empty when there
    // is no clip.
    std::string video_version(const std::string & id) const;

    // Read the whole clip into `bytes`. False when there is none.
    bool read(const std::string & id, std::string & bytes) const;

    // The clip's size without reading it, or -1 when there is none.
    int64_t bytes(const std::string & id) const;

    // Delete the clip. False when there was nothing to delete.
    bool remove(const std::string & id);

    // Delete every retained clip, for "clear videos". Returns how many files
    // went. The rows are the database's to drop; this is the bytes half, and
    // without it a cleared library leaves its disk full.
    int remove_all();

    // An id that can never name anything but a direct child of the root.
    static bool valid_id(const std::string & id);

    // The route that serves it, which the client validates a descriptor
    // against. Stated once, here, so the descriptor and the route cannot drift.
    static std::string url(const std::string & id);
    static std::string checkpoint_url(const std::string & id);
    static std::string checkpoint_url(const std::string & id, const std::string & version);
    static std::string thumbnail_url(const std::string & id, const std::string & version);
    static std::string checkpoint_thumbnail_url(const std::string & id, const std::string & version);

private:
    std::filesystem::path root;
    mutable std::mutex mutex;
    std::filesystem::path file_for(const std::string & id) const;
};
