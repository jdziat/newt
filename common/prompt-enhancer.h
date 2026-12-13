#pragma once

// LTX-2.5 prompt enhancer.
//
// LTX-2.5 does not expand its own prompts. `LTX2Pipeline`'s component order is
// `prompt_enhancer -> text_encoder -> connectors -> ...` and the enhancer is a
// SEPARATE Gemma-4 model, because (diffusers' own words) "LTX-2.5's text
// encoder isn't trained for enhancement, unlike LTX-2.0/2.3's". The official
// ComfyUI LTX-2.5 template ships that second model with enhancement ON.
//
// The system prompt below is `LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT` from
// `diffusers/pipelines/ltx2/utils.py`, verbatim. It is the spec for the
// training caption distribution: 150-220 words, one chronological paragraph,
// a mandatory shot-type / camera-motion / viewpoint triple woven into prose,
// and a full soundscape.
//
// This lives in `common/` and NOT in `src/llama-video-diffusion.cpp`
// deliberately. `common` links `llama` (see common/CMakeLists.txt), so
// `src/` cannot link `common` without a cycle -- and the enhancer needs
// `common_chat_templates_apply`, because Gemma-4's turn markers are
// `<|turn>role\n ... <turn|>\n`, which the built-in non-jinja
// `LLM_CHAT_TEMPLATE_GEMMA` in `src/llama-chat.cpp` does NOT emit (that
// one is Gemma-3's `<start_of_turn>`). Rendering the template by hand would be
// a second, silently-drifting copy of a template the tree already renders
// correctly. The enhancer is therefore a prompt-level transform applied by the
// CALLER before `llama_video_diffusion_txt2vid`, which is also the layer
// the reference pipeline runs it at.

#include <string>
#include <cstdint>

struct llama_model;
struct llama_context;

// `LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT`, verbatim from diffusers 0.40
// `pipelines/ltx2/utils.py:206`.
extern const char * const COMMON_LTX2_5_T2V_SYSTEM_PROMPT;

struct common_prompt_enhancer_params {
    std::string model_path;            // GGUF; empty = enhancer disabled

    int32_t  n_gpu_layers   = 99;      // offload; failure here falls back, never aborts
    int32_t  n_ctx          = 4096;
    int32_t  n_threads      = 0;       // 0 = library default

    // Reference `GEMMA4_PROMPT_ENHANCEMENT_CONFIG` (utils.py:76):
    //   max_new_tokens=600, seed=10, {"do_sample": False, "no_repeat_ngram_size": 5}
    // do_sample=False is GREEDY, so the first attempt is greedy and
    // deterministic. Retries deviate from the reference on purpose -- see
    // common_prompt_enhance's contract below.
    int32_t  max_new_tokens = 600;
    uint32_t seed           = 10;
    int32_t  no_repeat_ngram_size = 5;

    // The band, which the system prompt is RENDERED with (see
    // common_prompt_enhancer_system_prompt): the model is asked for the same
    // range it is judged against. The reference's own numbers are the default;
    // a caller may widen them, and
    // common_prompt_enhancer_max_words_for_rows says how far the loaded model
    // can go (measured: ~898 words fill LTX-2.5's 1024 connector rows).
    int32_t  min_words      = 150;
    int32_t  max_words      = 220;
    int32_t  max_attempts   = 3;

    bool     verbose        = false;   // log the rendered template and each attempt
};

enum common_prompt_enhancer_status {
    COMMON_PROMPT_ENHANCER_OK,          // in band on the first (greedy) attempt
    COMMON_PROMPT_ENHANCER_CLAMPED,     // over `max_words`, truncated at a sentence end
                                        // INTO the band -- `words <= max_words` holds
    COMMON_PROMPT_ENHANCER_RESAMPLED,   // greedy fell short; a later attempt landed in band
    COMMON_PROMPT_ENHANCER_OVER_BAND,   // NO attempt landed at or under `max_words` and the
                                        // clamp could not bring one in -- the longest-lived
                                        // honest outcome: ACCEPTED, but `words > max_words`
    COMMON_PROMPT_ENHANCER_TOO_SHORT,   // NO attempt reached `min_words` -- REJECTED
    COMMON_PROMPT_ENHANCER_FAILED,      // model missing / decode error -- REJECTED
};

struct common_prompt_enhancer_result {
    bool                         enhanced = false; // false => `caption` IS the raw prompt
    common_prompt_enhancer_status status  = COMMON_PROMPT_ENHANCER_FAILED;
    std::string                  caption;          // what should reach the text encoder
    int32_t                      words    = 0;     // word count of `caption`
    int32_t                      attempts = 0;
};

// Loads the model. Returns nullptr if `model_path` is empty, missing, or does
// not load. THIS IS NOT AN ERROR CONDITION for the caller: a null enhancer
// means "generate from the raw prompt", which is what the tree did before.
struct common_prompt_enhancer * common_prompt_enhancer_init(const common_prompt_enhancer_params & params);
void                            common_prompt_enhancer_free(struct common_prompt_enhancer * pe);

// Expand `user_prompt` into an LTX-2.5 training-style caption.
//
// CONTRACT, and it is the whole point of the type:
//   * `enhanced == true` implies `words >= params.min_words`. There is no path
//     that returns a short caption as an enhancement. A 12-word "enhanced"
//     caption is worse than the raw prompt, because the raw prompt at least
//     still trips the short-caption warning downstream.
//   * `enhanced == false` implies `caption == user_prompt`, byte for byte.
//   * Never throws, never aborts. Every failure degrades to the raw prompt.
//
// Attempt 1 is greedy (the reference's `do_sample=False`). If it lands below
// `min_words` the remaining attempts resample at temp 1.0 / top_p 0.95 with a
// stepped seed -- greedy has no second answer, so a retry that did not change
// the sampler would be the same tokens again. Over-long output is clamped to
// the last sentence boundary at or before `max_words`; if that clamp would
// leave fewer than `min_words`, or if no boundary falls inside the budget at
// all, the caption is kept unclamped -- and OUT OF BAND ABOVE is retried like
// out of band below. Only when no attempt lands inside the band is the least
// over-long candidate used, and then the status is OVER_BAND, never CLAMPED.
// So `status == CLAMPED` really does imply `words <= max_words`, which is the
// property the status exists to communicate.
common_prompt_enhancer_result common_prompt_enhance(
        struct common_prompt_enhancer * pe,
        const std::string             & user_prompt);

//
// Pure helpers -- no model, no context. Exposed so they can be tested and so
// callers can report the same numbers the enhancer decided on.
//

// Whitespace-separated tokens.
int32_t common_prompt_enhancer_word_count(const std::string & text);

// The system prompt with its word-band sentence rendered for this band.
std::string common_prompt_enhancer_system_prompt(int32_t min_words, int32_t max_words);

// The largest caption, in words, that fits `connector_rows` of the model's
// text-conditioning sequence while leaving `headroom_percent` of it unused.
// Measured on LTX-2.5: rows = 27 + 1.11 * words.
int32_t common_prompt_enhancer_max_words_for_rows(int32_t connector_rows, int32_t headroom_percent);

// Port of the reference's `clean_response` (prompt_enhancement.py:26): map the
// curly quotes / dashes / nbsp Gemma likes to insert onto ASCII, then drop
// everything before the first alphabetic character (Gemma likes to open with
// "**" or "Caption:").
std::string common_prompt_enhancer_clean_response(const std::string & text);

// Collapse to the single paragraph the system prompt mandates: every run of
// whitespace (newlines included) becomes one space, and the string is trimmed.
std::string common_prompt_enhancer_single_paragraph(const std::string & text);

// The accept/clamp/reject decision for ONE candidate, split out of
// `common_prompt_enhance` so it can be tested without a 5 GB model. Applies
// clean_response -> single_paragraph -> the band rule, in that order.
struct common_prompt_enhancer_verdict {
    // accept => the candidate is INSIDE [min_words, max_words] and can be used
    // as-is. It is not merely "not rejected": a candidate that is over the
    // ceiling and could not be clamped down has `accept == false` and
    // `over_band == true`, so that the retry loop gets another chance at an
    // in-band caption before anyone settles for it.
    bool        accept   = false;
    // clamped => it WAS over `max_words` and the truncation BIT, leaving a
    // caption inside the band. `clamped` therefore implies `words <= max_words`;
    // this is the whole point of the flag and the thing that used to be false.
    bool        clamped  = false;
    // over_band => still above `max_words`. Either no sentence terminator fell
    // inside the budget (the clamp returns its input untouched rather than
    // cutting mid-sentence), or clamping would have dropped it under the floor.
    // Mutually exclusive with `clamped`.
    bool        over_band = false;
    std::string caption;          // the cleaned candidate, clamped if `clamped`
    int32_t     words    = 0;
};
common_prompt_enhancer_verdict common_prompt_enhancer_judge(
        const std::string & raw_output,
        int32_t             min_words,
        int32_t             max_words);

// Truncate to at most `max_words` at the last sentence terminator ('.', '!',
// '?') that lies within the budget. Returns the input unchanged when it is
// already within budget, or when no sentence boundary is available.
std::string common_prompt_enhancer_clamp_words(const std::string & text, int32_t max_words);
