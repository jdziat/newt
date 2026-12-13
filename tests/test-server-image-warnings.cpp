// The two things a caller can get wrong about an in-context adapter, and the
// one thing this server must NOT say about them.
//
// An in-context (identity-edit / style-reference) adapter has two halves: a
// weight merge, and a reference-token block the DiT attends to. /v1/images/edits
// drives both. /v1/images/generations carries no reference image at all -- and
// krea2_install_references() then installs ZERO reference tokens
// (src/llama-diffusion.cpp:11533) -- so on that endpoint only the merge is
// doing anything, and it pulls every render toward the subject the adapter was
// trained on. That is what a caller who configures an identity adapter as the
// chat's image model runs into, and the server used to answer it with a 200 and
// silence.
//
// THE THING IT MUST NOT SAY IS THE FLOOR SENTENCE. LORA_IN_CONTEXT_MIN_SCALE
// (0.6) was measured against a reference being COPIED VERBATIM instead of
// edited. A text-to-image request has no reference to copy, so repeating that
// sentence there would describe a failure mode the request cannot have. The
// txt2img warning therefore names no scale and no range: no strength sweep has
// been run for a referenceless in-context merge on this tree.

#include "server-diffusion-models.h"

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
    // 1. The case that was silent: an in-context adapter merged for a request
    //    that carries no reference.
    {
        const std::string w = lora_in_context_unused_warning(
            "krea2-identity-edit-r128.gguf", /*lora_in_context=*/true,
            /*request_has_references=*/false, /*scale=*/1.0f);
        TEST_ASSERT(!w.empty(),
            "an in-context adapter on a referenceless request must warn");
        TEST_ASSERT(contains(w, "krea2-identity-edit-r128.gguf"),
            "the warning must name the adapter the caller selected");
        TEST_ASSERT(contains(w, "/v1/images/edits"),
            "the warning must name the endpoint that CAN use the references");
        TEST_ASSERT(contains(w, "rendered as asked"),
            "this is a warning on a 200, not a refusal: it must say the image was made");
        TEST_PASS("in-context adapter without references warns");
    }

    // 2. The floor sentence must not leak onto this path. A test that only
    //    asserted "some warning came back" would pass while the server told a
    //    txt2img caller its nonexistent reference was being copied.
    {
        const std::string w = lora_in_context_unused_warning(
            "krea2-identity-edit-r128.gguf", true, false, 1.0f);
        TEST_ASSERT(!contains(w, "verbatim"),
            "a referenceless request has no reference to copy verbatim");
        TEST_ASSERT(!contains(w, "0.6") && !contains(w, "0.7"),
            "the measured floor was measured on references; this path must name no range");
        TEST_PASS("the copy-verbatim floor is not repeated where it cannot apply");
    }

    // 3. The two cases that must stay silent. Without these the warning could
    //    be hardcoded to always fire and both assertions above would still pass.
    {
        TEST_ASSERT(lora_in_context_unused_warning("x.gguf", true, true, 1.0f).empty(),
            "an edit request DOES drive the reference path: it must not warn");
        TEST_ASSERT(lora_in_context_unused_warning("x.gguf", false, false, 1.0f).empty(),
            "an ordinary style adapter has no reference half to leave unused");
        // Scale 0 is the documented identity merge: nothing is pulling the
        // render anywhere, so the sentence would be false.
        TEST_ASSERT(lora_in_context_unused_warning("x.gguf", true, false, 0.0f).empty(),
            "a scale-0 merge changes nothing: it must not be reported as steering the render");
        TEST_PASS("edits, style adapters and the identity merge stay silent");
    }

    // 4. The floor sentence itself still belongs to the edits path, and still
    //    carries its measured numbers -- this change must not have moved them.
    {
        TEST_ASSERT(diffusion_model_info::LORA_IN_CONTEXT_MIN_SCALE == 0.6,
            "the published floor must remain the measured 0.6");
        TEST_PASS("the measured floor is unchanged");
    }

    // 5. THE AUTO-ADAPTER RULE. A Krea-2 pipeline with references gets the
    //    identity adapter when the checkpoint is plain text-to-image, and NO
    //    adapter when the file is already a fused identity checkpoint. Getting
    //    this wrong is not a style preference: on 2026-09-24 the fused
    //    checkpoint plus the adapter applied the identity transform twice and
    //    every still came back as noise, at ~10 minutes per checkpoint because
    //    the loader dropped and re-merged ~15 GB each time.
    {
        const std::string fused = "krea2-turbo-identity-q4_0.gguf";
        TEST_ASSERT(krea2_auto_identity_lora(fused, /*known=*/true,
                                             /*premerged=*/true, /*refs=*/true).empty(),
            "a FUSED in-context checkpoint must not get a second identity merge");
        TEST_ASSERT(krea2_auto_identity_lora("krea2-turbo-q8_0.gguf", true, false, true) ==
                    "krea2-identity-edit-r128.gguf",
            "a plain Krea-2 checkpoint needs the adapter to reach the reference path");
        TEST_PASS("a fused Krea-2 checkpoint gets no adapter, a plain one does");
    }

    // 6. The rule is scoped to the requests and models that can use it. A
    //    pipeline with no references, and a non-Krea model, must both come back
    //    empty -- otherwise this would merge a Krea adapter onto Qwen or Flux.
    {
        TEST_ASSERT(krea2_auto_identity_lora("krea2-turbo-q8_0.gguf", true, false,
                                             /*refs=*/false).empty(),
            "a pipeline with no references has no reference path to install");
        TEST_ASSERT(krea2_auto_identity_lora("flux-klein-q8_0.gguf", true, false, true).empty(),
            "a non-Krea model must never be handed the Krea identity adapter");
        TEST_ASSERT(krea2_auto_identity_lora("", true, false, true).empty(),
            "an unnamed model gets no guess");
        // An UNKNOWN model is not asserted to be fused, so it keeps the old
        // behaviour: named krea*, references present, adapter supplied. This
        // keeps on-demand loads working before the registry has the row.
        TEST_ASSERT(krea2_auto_identity_lora("krea2-turbo-q8_0.gguf", /*known=*/false,
                                             /*premerged=*/false, true) ==
                    "krea2-identity-edit-r128.gguf",
            "an unindexed Krea model keeps the previous adapter-on behaviour");
        TEST_PASS("the auto-adapter rule stays scoped to Krea with references");
    }

    // 7. THE EXPLICIT-PIN REFUSAL. Auto-selection was only half the bug: a
    //    caller who pinned the identity adapter by hand (a pipeline settings
    //    save, or the chat image tool) reproduced the same noise, and that was
    //    confirmed live -- a pinned request on the fused checkpoint rendered
    //    pure noise in 16 s. The pair is now refused by name.
    {
        TEST_ASSERT(fused_checkpoint_rejects_in_context_adapter(true, true),
            "a fused checkpoint plus an in-context adapter must be refused");
        TEST_ASSERT(!fused_checkpoint_rejects_in_context_adapter(true, false),
            "an ORDINARY style adapter carries no reference half: it must stay allowed");
        TEST_ASSERT(!fused_checkpoint_rejects_in_context_adapter(false, true),
            "a plain checkpoint NEEDS the in-context adapter: refusing it would break references");
        TEST_ASSERT(!fused_checkpoint_rejects_in_context_adapter(false, false),
            "no fused file, no in-context adapter: nothing to refuse");
        TEST_PASS("only the fused-checkpoint-plus-in-context-adapter pair is refused");
    }

    printf("All image-warning tests passed\n");
    return 0;
}
