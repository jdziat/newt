// What kind of artifact is a router preset pointing at?
//
// P2-7, and Phase-5 review finding 1 (MEDIUM).
//
// The picker was 27 raw GGUF filenames including an embedder and a diffusion
// model that cannot chat. The server now classifies each preset from the GGUF's
// own KV section and the operator's own preset keys, never from a filename.
//
// THE DEFECT THIS FILE EXISTS TO PREVENT COMING BACK: `classify_preset_model`
// read only `LLAMA_ARG_MODEL`. Auto-discovery does not always write that
// key -- `common_preset_context::load_from_models_dir` writes
// `LLAMA_ARG_DIFFUSION_MODEL` for a detected diffusion GGUF and
// `LLAMA_ARG_VIDEO_MODEL` for a video one -- and a `--models-dir` full of
// GGUFs is PRECISELY how a picker acquires 27 rows. So a Flux checkpoint and a
// Wan video model both came back `kind: "chat", capabilities: ["completion"]`:
// the exact P2-7 defect, surviving on the most likely production path, now
// carrying a server-asserted capability they cannot honour.
//
// THE BITE: drop either generation key from `classify_preset_model` and the
// first two tests below fail by name. Make the classifier hide a model on
// ABSENCE of evidence and the conservatism tests fail.
//
// Compiles server-model-kind.cpp directly, the same arrangement
// test-server-db-reconcile uses for server-db.cpp, so no HTTP stack is dragged
// in and the test drives the REAL function the endpoint calls.

#include "server-model-kind.h"

#include "preset.h"

#include <cstdio>
#include <cstring>
#include <string>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while (0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// A preset carrying exactly one key, built through the real preset context so
// the key names are the ones the router actually uses rather than strings this
// test invented.
static common_preset preset_with(common_preset_context & ctx,
                                 const char * env_key,
                                 const std::string & value) {
    common_preset preset;
    preset.name = "under-test";
    preset.set_option(ctx, env_key, value);
    return preset;
}

// ---------------------------------------------------------------------------
// FINDING 1 -- every way a preset can name a model
// ---------------------------------------------------------------------------
static int test_models_dir_diffusion_is_never_chat() {
    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);

    // The path need not exist: the point is that the KEY's presence is the
    // answer. An unreadable GGUF behind `-m` is deliberately chat (see below);
    // an unreadable GGUF behind `--diffusion-model` must NOT be, because the
    // only thing that will ever load it is the diffusion loader.
    const common_preset diffusion =
        preset_with(ctx, "LLAMA_ARG_DIFFUSION_MODEL", "/models/flux1-dev-Q8_0.gguf");
    const router_model_kind dk = classify_preset_model(diffusion);

    TEST_ASSERT(dk.kind == MODEL_KIND_DIFFUSION,
                "a preset served by --diffusion-model must classify as diffusion. This is the "
                "review's live reproduction: a Flux checkpoint in a --models-dir came back "
                "kind:'chat' with capabilities:['completion'] it cannot honour");
    TEST_ASSERT(!dk.reason.empty(),
                "a withheld model must carry a reason, or the picker hides a row and cannot "
                "say what hid it");

    const common_preset video =
        preset_with(ctx, "LLAMA_ARG_VIDEO_MODEL", "/models/wan2.1-t2v-14b-Q4_K_M.gguf");
    const router_model_kind vk = classify_preset_model(video);

    TEST_ASSERT(vk.kind == MODEL_KIND_DIFFUSION,
                "a preset served by --video-model must classify as diffusion too -- the review "
                "reproduced a Wan video model offered as a chat model");

    printf("  --diffusion-model -> %s; --video-model -> %s\n", dk.kind.c_str(), vk.kind.c_str());
    TEST_PASS("test_models_dir_diffusion_is_never_chat");
    return 0;
}

// ---------------------------------------------------------------------------
// The pipeline declaration is not a hint to be weighed against the file
// ---------------------------------------------------------------------------
static int test_pipeline_declaration_outranks_an_unreadable_file() {
    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);

    // A path that cannot be opened at all. Through `-m` this is chat, on
    // purpose. Through `--diffusion-model` it must still be diffusion: no
    // reading of a file can override a statement about which pipeline serves it.
    const common_preset unreadable_chat =
        preset_with(ctx, "LLAMA_ARG_MODEL", "/nonexistent/nothing-here.gguf");
    TEST_ASSERT(classify_preset_model(unreadable_chat).kind == MODEL_KIND_CHAT,
                "an unreadable GGUF behind -m stays SELECTABLE -- hiding a working chat model "
                "is a worse failure than showing one extra row, and exclusion requires "
                "positive evidence");

    const common_preset unreadable_diffusion =
        preset_with(ctx, "LLAMA_ARG_DIFFUSION_MODEL", "/nonexistent/nothing-here.gguf");
    TEST_ASSERT(classify_preset_model(unreadable_diffusion).kind == MODEL_KIND_DIFFUSION,
                "but an unreadable GGUF behind --diffusion-model is still not a chat model: "
                "the preset SAID which pipeline serves it");

    TEST_PASS("test_pipeline_declaration_outranks_an_unreadable_file");
    return 0;
}

// ---------------------------------------------------------------------------
// The operator's --embeddings declaration, and its direction
// ---------------------------------------------------------------------------
static int test_preset_declaration_only_ever_demotes() {
    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);

    common_preset served_as_embedder;
    served_as_embedder.name = "under-test";
    served_as_embedder.set_option(ctx, "LLAMA_ARG_MODEL", "/nonexistent/qwen3.gguf");
    served_as_embedder.set_option(ctx, "LLAMA_ARG_EMBEDDINGS", "true");

    const router_model_kind k = classify_preset_model(served_as_embedder);
    TEST_ASSERT(k.kind == MODEL_KIND_EMBEDDING,
                "a model served with --embeddings answers /v1/embeddings whatever the weights "
                "could do; this instance is not a chat model");

    // And it never PROMOTES: a diffusion preset does not become chat or
    // embedding because some other flag is set.
    common_preset diffusion_with_flag;
    diffusion_with_flag.name = "under-test";
    diffusion_with_flag.set_option(ctx, "LLAMA_ARG_DIFFUSION_MODEL", "/nonexistent/sd35.gguf");
    diffusion_with_flag.set_option(ctx, "LLAMA_ARG_EMBEDDINGS", "true");
    TEST_ASSERT(classify_preset_model(diffusion_with_flag).kind == MODEL_KIND_DIFFUSION,
                "the pipeline declaration wins; --embeddings cannot make a diffusion artifact "
                "answer /v1/embeddings");

    TEST_PASS("test_preset_declaration_only_ever_demotes");
    return 0;
}

// ---------------------------------------------------------------------------
// Conservatism: absence of information is never grounds for hiding
// ---------------------------------------------------------------------------
static int test_absent_information_stays_selectable() {
    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);

    common_preset empty;
    empty.name = "under-test";
    TEST_ASSERT(classify_preset_model(empty).kind == MODEL_KIND_CHAT,
                "a preset naming no model file at all must stay selectable");

    TEST_ASSERT(classify_gguf_artifact("").kind == MODEL_KIND_CHAT,
                "an empty path is not evidence of anything");
    TEST_ASSERT(classify_gguf_artifact("/nonexistent/x.gguf").kind == MODEL_KIND_CHAT,
                "an unreadable header is not evidence of anything");

    TEST_PASS("test_absent_information_stays_selectable");
    return 0;
}

int main() {
    int failures = 0;

    printf("=== server model-kind classification ===\n");
    failures += test_models_dir_diffusion_is_never_chat();
    failures += test_pipeline_declaration_outranks_an_unreadable_file();
    failures += test_preset_declaration_only_ever_demotes();
    failures += test_absent_information_stays_selectable();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) FAILED\n", failures);
    return 1;
}
