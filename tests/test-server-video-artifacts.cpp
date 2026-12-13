// A CLIP YOU CAN OPEN AGAIN TOMORROW.
//
// Images have had a durable store since the retention work: the bytes live in
// <artifacts-dir>/<id>/, GET /v1/images/generations/{id}/artifacts/{index}
// serves them, and the gallery re-fetches them on any browser. Video had none.
// The mp4 was written to a temp file ONLY for `response_format=url`, which the
// web UI never asks for, so a clip existed exactly as long as the browser tab
// that rendered it: reload on another machine and the gallery had a record with
// nothing to play.
//
// This pins the store's contract, which is the half a route can be built on.
// The id rules are the ones that matter: a path is NEVER accepted from an HTTP
// caller, so an id carrying a separator or a parent reference must be refused
// before it can name a file outside the root.

#include "server-video-artifacts.h"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

int main() {
    const auto root = std::filesystem::temp_directory_path() / "llama-video-artifacts-test";
    std::filesystem::remove_all(root);

    // 1. Round trip: what went in comes back out, byte for byte.
    {
        server_video_artifacts store(root.string());
        const std::vector<uint8_t> mp4 = {0, 0, 0, 0x20, 'f', 't', 'y', 'p', 'i', 's', 'o', 'm'};
        TEST_ASSERT(store.save("vid-abc123", mp4), "a clip must be storable");
        std::string out;
        TEST_ASSERT(store.read("vid-abc123", out), "a stored clip must be readable");
        TEST_ASSERT(out.size() == mp4.size(), "the read must be the whole file");
        TEST_ASSERT(std::equal(mp4.begin(), mp4.end(), out.begin()),
            "the bytes must survive the round trip unchanged");
        TEST_ASSERT(store.bytes("vid-abc123") == (int64_t) mp4.size(),
            "the size must be reportable without reading the file");
        TEST_PASS("a clip round-trips through the store");
    }

    // 2. It SURVIVES the process. A store that only works in-memory would pass
    //    case 1 and fail the thing the feature exists for.
    {
        server_video_artifacts reopened(root.string());
        std::string out;
        TEST_ASSERT(reopened.read("vid-abc123", out), "a clip must outlive the store object");
        TEST_ASSERT(!out.empty(), "the reopened read must return the bytes");
        TEST_PASS("a clip survives a restart");
    }

    // 3. Ids are never paths. Each of these would escape the root if the id
    //    were pasted into a filename, and an HTTP caller supplies the id.
    {
        server_video_artifacts store(root.string());
        for (const char * bad : {"../etc/passwd", "vid/../..", "vid/sub", "", "vid abc",
                                 "vid\\abc", ".", ".."}) {
            std::string out;
            TEST_ASSERT(!server_video_artifacts::valid_id(bad), bad);
            TEST_ASSERT(!store.read(bad, out), "a refused id must read nothing");
            TEST_ASSERT(!store.save(bad, {1, 2, 3}), "a refused id must write nothing");
        }
        TEST_ASSERT(server_video_artifacts::valid_id("vid-abc123"), "an ordinary id must be accepted");
        TEST_PASS("an id can never name a path");
    }

    // 4. Removal, because "clear videos" must take the bytes with it. A store
    //    that forgets the row and keeps the file fills the disk silently.
    {
        server_video_artifacts store(root.string());
        TEST_ASSERT(store.remove("vid-abc123"), "an existing clip must be removable");
        std::string out;
        TEST_ASSERT(!store.read("vid-abc123", out), "a removed clip must be gone");
        TEST_ASSERT(store.bytes("vid-abc123") < 0, "a removed clip reports no size");
        TEST_ASSERT(!store.remove("vid-never-existed"), "removing nothing reports nothing removed");
        TEST_PASS("removal takes the bytes");
    }

    // 5. The published URL is the one the client validates against, so it is
    //    the store's to state and not a string each caller rebuilds.
    {
        TEST_ASSERT(server_video_artifacts::url("vid-abc123") ==
                    "./v1/videos/generations/vid-abc123/artifacts/0",
            "the descriptor URL must match the served route");
        TEST_PASS("the store publishes its own URL");
    }

    std::filesystem::remove_all(root);
    printf("All video-artifact tests passed\n");
    return 0;
}
