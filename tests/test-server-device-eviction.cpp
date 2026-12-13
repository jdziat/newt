// The image model and the video model want the same VRAM, and the video side
// used to lose without saying so.
//
// MEASURED on 96 GiB GPU: after the chat's image tool rendered,
// krea2-turbo-q4_0 held 94.4 of 97.9 GiB. The next LTX-2.5 render
// could not allocate 1014 MiB for the DiT forward weights, printed
// "falling back to the CPU" to the server log, and ran the 22B DiT on the host:
// GPU utilisation 0%, 754% CPU, nothing in the HTTP response saying the render
// had become hours long. The identical request after the image model was gone
// ran on the GPU and finished in about 2.5 minutes.
//
// So a video render now EVICTS the resident image model first. The decision is
// here, apart from the routes, because the two cases that must NOT evict are
// the ones worth pinning: an image render in flight (evicting under it would
// free weights mid-sample), and nothing resident (an "evicted" report naming
// no model is a lie a client would act on).

#include "server-video.h"

#include <cstdio>
#include <string>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

static bool contains(const std::string & hay, const char * needle) {
    return hay.find(needle) != std::string::npos;
}

int main() {
    // 1. The case the fleet hit: an image model resident, nothing using it.
    {
        const auto d = video_should_evict_image_model(
            /*image_model_resident=*/true, /*image_busy=*/false);
        TEST_ASSERT(d.evict, "an idle resident image model must be evicted before a video render");
        TEST_ASSERT(d.reason.empty(), "an eviction that happens needs no refusal reason");
        TEST_PASS("an idle image model is evicted");
    }

    // 2. A render in flight. Freeing its weights mid-sample is worse than a
    //    slow video render, so this must not evict -- and must say why, because
    //    the caller is about to get a CPU-speed render and deserves the reason.
    {
        const auto d = video_should_evict_image_model(true, /*image_busy=*/true);
        TEST_ASSERT(!d.evict, "an image render in flight must not have its weights freed");
        TEST_ASSERT(!d.reason.empty(), "a refusal to evict must carry its reason");
        TEST_ASSERT(contains(d.reason, "image"),
            "the reason must name what is holding the memory");
        TEST_PASS("a busy image pipeline is left alone, with a reason");
    }

    // 3. Nothing resident. Without this the decision could be hardcoded to
    //    evict and cases 1 and 2 would both still pass, while the server
    //    reported evicting a model that was never loaded.
    {
        const auto d = video_should_evict_image_model(/*image_model_resident=*/false, false);
        TEST_ASSERT(!d.evict, "there is nothing to evict when no image model is resident");
        TEST_ASSERT(d.reason.empty(), "nothing to do is not a refusal");
        const auto busy = video_should_evict_image_model(false, true);
        TEST_ASSERT(!busy.evict && busy.reason.empty(),
            "no model resident stays a no-op even if the image pipeline is busy");
        TEST_PASS("no resident image model is a silent no-op");
    }

    // 5. THE CHAT MODELS WANT THE SAME VRAM, and losing that one is worse.
    //
    // MEASURED on 96 GiB GPU: a 60-second render asked
    // for from chat placed the LTX-2.5 DiT next to the router's resident chat
    // models and the process ABORTED -- "CUDA error: the resource allocation
    // failed", status=6/ABRT -- taking every chat on the host with it. ggml
    // raises an allocation failure by killing the process, not by failing the
    // request, so the only fix available to the routes is to not be in that
    // position.
    {
        const std::string one  = video_llm_eviction_note(1, "");
        const std::string many = video_llm_eviction_note(3, "");
        TEST_ASSERT(contains(one, "1 chat model") && !contains(one, "models"),
                    "one instance is singular");
        TEST_ASSERT(contains(many, "3 chat models"), "three instances are plural");
        TEST_PASS("an eviction note counts what it stopped");
    }
    {
        // Nothing stopped is not an eviction, whatever the reason says.
        TEST_ASSERT(video_llm_eviction_note(0, "").empty(),
                    "no instances and no reason is silence, not a claim");
        TEST_ASSERT(video_llm_eviction_note(0, "the router had no models") == "the router had no models",
                    "a reason survives untouched when nothing was stopped");
        TEST_ASSERT(!contains(video_llm_eviction_note(0, "nope"), "stopped"),
                    "a failed eviction never reads as a successful one");
        TEST_PASS("an eviction note never claims a stop that did not happen");
    }
    {
        // The two notes are joined for one response field, and an absent half
        // must not leave a dangling separator a reader would parse as a second
        // clause.
        TEST_ASSERT(video_device_note_join("a", "b") == "a; b", "both halves join");
        TEST_ASSERT(video_device_note_join("", "b") == "b", "an empty first half adds nothing");
        TEST_ASSERT(video_device_note_join("a", "") == "a", "an empty second half adds nothing");
        TEST_ASSERT(video_device_note_join("", "").empty(), "two empty halves stay empty");
        TEST_PASS("device notes join without inventing punctuation");
    }

    printf("All device-eviction tests passed\n");
    return 0;
}
