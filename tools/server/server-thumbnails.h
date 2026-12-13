#pragma once

#include <filesystem>
#include <string>

// SMALL, CACHED PREVIEWS OF RETAINED ARTIFACTS.
//
// The gallery and the video pipeline page used to render every clip as a live
// <video> (or download the whole mp4 as a blob) and every still at full size,
// so opening a page with 45 checkpoints and 16 segments pulled well over a
// hundred megabytes before anything was clicked. A thumbnail is one JPEG,
// SERVER_THUMBNAIL_WIDTH wide, extracted once with the ffmpeg CLI (the same
// dependency concat already uses) and cached on disk next to its source.
//
// The cache is keyed by modification time: a thumbnail older than its source
// (a regenerated checkpoint, a re-rendered segment) is rebuilt on the next
// request. Writes are atomic (temp file + rename), so a concurrent reader sees
// either the old thumbnail or the new one, never half a file.
constexpr int SERVER_THUMBNAIL_WIDTH = 480;

// Return the JPEG thumbnail of the media file `source` (an mp4 when `video`,
// otherwise an image ffmpeg can read), building it into `cache` when it is
// missing or older than the source. False, with `error` set, when the source
// is missing or ffmpeg fails; never throws.
bool server_thumbnail(const std::filesystem::path & source, const std::filesystem::path & cache,
                      bool video, std::string & jpeg, std::string & error);

// Build the cached thumbnail without reading it back, for warming the cache
// right after an artifact is written. Failures are ignored by design: a
// missing thumbnail is rebuilt on first request.
void server_thumbnail_warm(const std::filesystem::path & source, const std::filesystem::path & cache, bool video);
