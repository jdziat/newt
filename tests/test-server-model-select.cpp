// Two production bugs, locked down.
//
// BUG 1 -- the response's "model" field lied. A genuine LTX-2.5 render on
// Node B returned `"model": "animatediff"`. The generation was correct
// (the log showed the LTX-2.5 DiT swapped in, 25 frames at 24 fps, and 48480
// audio frames, which AnimateDiff cannot produce at all) and only the LABEL was
// wrong, because the handler echoed the REQUEST's `model` string, whose default
// is the literal "animatediff". It nearly caused a correct deployment to be
// reported as a failure.
//
// BUG 2 -- Node A returned 503 "No video diffusion model loaded" while
// .153 and .101 served LTX-2.5, from byte-identical bundles, systemd units and
// binaries. The difference was warmth, not configuration: an unspecified `model`
// meant strictly "serve whatever is loaded", and neither host loads a video
// model at startup, so only a host where some earlier request had named the DiT
// by filename could serve one.
//
// A test that merely asserts the field is a string, or that some name comes
// back, would pass against both bugs. These assert the two properties that were
// actually violated: the id follows the LOADED PATH and not the request, and a
// request naming nothing resolves against what is INSTALLED.

#include "server-model-select.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

static diffusion_model_info mk(const std::string & id,
                               const std::string & path,
                               diffusion_model_category cat) {
    diffusion_model_info m;
    m.id = id;
    m.path = path;
    m.category = cat;
    return m;
}

static const char * LTX2_PATH =
    "/opt/llama/models/gen/ltx2-22b-distilled/ltx2-22b-distilled-dit-q4_k_m.gguf";
static const char * LTX2_ID = "ltx2-22b-distilled-dit-q4_k_m.gguf";

// ---------------------------------------------------------------- Bug 1
static int test_response_model_id_reports_what_ran() {
    // THE EXACT PRODUCTION CASE. The request omitted `model`, so the handler's
    // default "animatediff" was what got echoed, while the LTX-2.5 DiT was the
    // model actually loaded and generating.
    const std::string reported = server_response_model_id(LTX2_PATH, "animatediff");
    TEST_ASSERT(reported == LTX2_ID,
                "a response for a render produced by the LTX-2.5 DiT must not say 'animatediff'");
    TEST_ASSERT(reported != "animatediff",
                "this is the assertion the shipped bug failed");

    // A hardcoded answer would pass the line above and fail here: the value has
    // to TRACK the loaded model, not be a nicer constant.
    TEST_ASSERT(server_response_model_id("/models/animatediff-sd15-f16.gguf", "ltx2") ==
                    "animatediff-sd15-f16.gguf",
                "the field must follow the loaded path in BOTH directions -- naming LTX-2.5 in "
                "the request must not make an AnimateDiff render claim to be LTX-2.5");

    // ... and stale state would pass both: two different loads must not report
    // the same id.
    TEST_ASSERT(server_response_model_id(LTX2_PATH, "x") !=
                    server_response_model_id("/models/svd-xt-q8_0.gguf", "x"),
                "two different loaded models must report two different ids");

    // The id is the registry key, so it round-trips: feed it back as `model`
    // and the same file resolves. A full path here would not.
    TEST_ASSERT(reported.find('/') == std::string::npos,
                "the reported id must be the filename the registry keys on, not a path");

    // The request value is used ONLY when there is nothing loaded -- a state in
    // which the handler cannot generate anyway.
    TEST_ASSERT(server_response_model_id("", "animatediff") == "animatediff",
                "with no model loaded there is nothing truer to report");

    // Degenerate paths must not produce an empty label.
    TEST_ASSERT(server_response_model_id("model.gguf", "req") == "model.gguf",
                "a bare filename is already the id");
    TEST_ASSERT(!server_response_model_id("/opt/models/", "req").empty(),
                "a trailing slash must not erase the label");

    TEST_PASS("test_response_model_id_reports_what_ran");
    return 0;
}

// ---------------------------------------------------------------- Bug 2
static int test_video_autoselect() {
    diffusion_model_info picked;
    std::vector<std::string> candidates;

    // .44.168 and .16.153 both index exactly one video model. Cold or warm, a
    // request that names none must land on it.
    std::vector<diffusion_model_info> fleet = {
        mk("FireRed-OCR-mmproj-BF16.gguf", "/opt/m/FireRed-OCR-mmproj-BF16.gguf", DIFFUSION_MODEL_TEXT_ENCODER),
        mk("qwen-image-2512-Q8_0.gguf",    "/opt/m/qwen-image-2512-Q8_0.gguf",    DIFFUSION_MODEL_IMAGE),
        mk(LTX2_ID,                        LTX2_PATH,                             DIFFUSION_MODEL_VIDEO),
        mk("sd15-llama-q8_0.gguf",    "/opt/m/sd15-llama-q8_0.gguf",    DIFFUSION_MODEL_IMAGE),
    };
    TEST_ASSERT(server_video_autoselect(fleet, picked, candidates) == SERVER_VIDEO_AUTOSELECT_OK,
                "the host's one installed video model must be selectable without being named");
    TEST_ASSERT(picked.id == LTX2_ID, "and it must be the LTX-2.5 DiT, not an image model");
    TEST_ASSERT(picked.path == LTX2_PATH, "the path is what gets loaded, so it must come through");

    // THE DISCRIMINATING CASE. An implementation that just took the first entry,
    // or the first video-ish name, would pass everything above. Non-video
    // categories must never be selected even when they sort first and even when
    // they are the only thing installed -- loading an image GGUF into the video
    // context is the 500 this whole path exists to avoid.
    std::vector<diffusion_model_info> images_only = {
        mk("aaa-image.gguf", "/opt/m/aaa-image.gguf", DIFFUSION_MODEL_IMAGE),
        mk("bbb-vae.gguf",   "/opt/m/bbb-vae.gguf",   DIFFUSION_MODEL_VAE),
    };
    TEST_ASSERT(server_video_autoselect(images_only, picked, candidates) == SERVER_VIDEO_AUTOSELECT_NONE,
                "a host with no video model installed must still be told so -- the 503 is correct there");
    TEST_ASSERT(candidates.empty(), "and must offer no candidates");

    TEST_ASSERT(server_video_autoselect({}, picked, candidates) == SERVER_VIDEO_AUTOSELECT_NONE,
                "an empty registry is the same answer");

    // Ambiguity is REFUSED, not resolved by sort order. Silently picking one of
    // several recreates bug 1 in a new shape: a caller who named nothing getting
    // a model nobody chose.
    std::vector<diffusion_model_info> two_video = {
        mk(LTX2_ID,          LTX2_PATH,               DIFFUSION_MODEL_VIDEO),
        mk("svd-xt-q8_0.gguf", "/opt/m/svd-xt-q8_0.gguf", DIFFUSION_MODEL_VIDEO),
    };
    TEST_ASSERT(server_video_autoselect(two_video, picked, candidates) == SERVER_VIDEO_AUTOSELECT_AMBIGUOUS,
                "two installed video models must not be silently disambiguated");
    TEST_ASSERT(candidates.size() == 2,
                "and the refusal must name every candidate so the caller can pick one");

    TEST_PASS("test_video_autoselect");
    return 0;
}

// -------------------------------------------- image path, same class of defect
static int test_image_legacy_aliases() {
    // Only the three documented family aliases keep their metadata-only meaning.
    TEST_ASSERT(is_legacy_image_model_alias(""),      "an absent model is not a request for one");
    TEST_ASSERT(is_legacy_image_model_alias("sd15"),  "documented alias");
    TEST_ASSERT(is_legacy_image_model_alias("sdxl"),  "documented alias");
    TEST_ASSERT(is_legacy_image_model_alias("flux"),  "documented alias");

    // THE ONE THAT BIT: the registry keys on installed filenames, so the natural
    // short name does not resolve. It must now be refused rather than silently
    // generating with whatever is resident.
    TEST_ASSERT(!is_legacy_image_model_alias("sd15-llama"),
                "'sd15-llama' is a name a caller MEANT, and it does not resolve -- it must "
                "reach the registry lookup and be refused, not be waved through as a family alias");
    TEST_ASSERT(!is_legacy_image_model_alias("sd15-llama-q8_0.gguf"),
                "a real registry id must go to the registry");
    TEST_ASSERT(!is_legacy_image_model_alias("nonexistent-model"),
                "an outright typo must be refusable");

    TEST_PASS("test_image_legacy_aliases");
    return 0;
}

int main() {
    printf("Running server model-selection tests\n\n");
    int failed = 0;
    failed += test_response_model_id_reports_what_ran();
    failed += test_video_autoselect();
    failed += test_image_legacy_aliases();
    if (failed) {
        printf("\n%d test(s) FAILED\n", failed);
        return 1;
    }
    printf("\nAll server model-selection tests passed\n");
    return 0;
}
