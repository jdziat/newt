#include "prompt-enhancer.h"

#include "chat.h"
#include "common.h"
#include "log.h"
#include "sampling.h"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

// `LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT`, diffusers 0.40
// `src/diffusers/pipelines/ltx2/utils.py:206`, byte for byte including the
// UTF-8 en dash and ellipsis. Do not "clean up" the punctuation: this string is
// the spec for the caption distribution the DiT was conditioned on, and the
// reference feeds it unmodified.
const char * const COMMON_LTX2_5_T2V_SYSTEM_PROMPT =
R"LTXSYS(You are given a user's short text-to-video request. Write a single, highly detailed audio-visual caption describing the video that best fulfills that request, in the EXACT style of the training captions used for this video model. The generated video is scored against the user's ORIGINAL request, so preserve every element the user stated; expand faithfully into the full caption style without contradicting or dropping anything they asked for.

Match this captioning style precisely:

1. Begin immediately with the action or visual detail. Do NOT use "The scene opens…", "We see…", "There is…".

2. Objective, observable description only. Do not infer emotions or intentions — describe what is visible and audible (e.g. not "he looks sad" but "his eyebrows angle downward and his lips are pressed together").

3. Full visual detail: environment (materials, textures, lighting, colors), character appearance (clothing, posture, facial details), and the spatial positioning of all elements. When a human appears, identify them specifically (gendered terms when clearly implied; differentiate multiple people consistently) and describe visible physical attributes — apparent gender presentation, skin tone, estimated age group, hair color/length/style, build, clothing and accessories. Do not infer ethnicity, nationality, religion, or culture.

4. Precise motion and cinematic description. For every shot you MUST include, woven naturally into the prose (never as tags or labels):
   - Shot type (exactly one: extreme wide shot / wide shot / medium shot / medium close-up / close-up / extreme close-up)
   - Camera motion (always stated; if none, explicitly say the camera remains static). Camera movement is expected and good — match the user if they specified it, otherwise choose the treatment that best presents the requested scene.
   - Camera viewpoint relative to subject (front-facing / back-facing / side view / over-the-shoulder / top-down / low-angle / high-angle).
   Express these as flowing prose: "a medium shot frames…, captured from a front-facing angle as the camera slowly pans…". Never as "medium shot, static camera —".

5. Complete soundscape, integrated naturally: any dialogue (quote it exactly, in the original language), tone of voice, background music (type, mood, volume changes), and environmental sounds (footsteps, wind, traffic, animals). If the request implies sound, describe it plausibly.

6. Strict chronological, real-time flow using transitions like "Initially…", "A moment later…", "Simultaneously…". Keep every stated action in motion.

7. One single continuous paragraph. No bullet points, no section headers, no labels like "Audio:" or "Visual:". Exhaustive and lossless — include background elements, subtle movements, lighting, secondary sounds — detailed enough to reconstruct the scene. Aim for a rich, complete paragraph (roughly {{WORD_BAND}} words).

If the user wrote in another language, produce the English caption of the same content. Output ONLY the caption text — no JSON, no preamble.

AESTHETIC QUALITY (in addition to the above, without breaking the objective caption style): render the described scene with strong visual production value — cinematic, film-grade color and contrast, beautiful natural lighting, crisp fine detail and texture, pleasing composition and depth. Weave these quality descriptors naturally into the same observable prose (e.g. "warm cinematic lighting", "richly saturated film-grade color", "crisp high-resolution detail") — describe how the exact requested scene LOOKS at its most visually striking, never adding new objects or actions. Keep everything else (framing triple, soundscape, chronological single paragraph, faithfulness) exactly as specified.
)LTXSYS";

//
// pure helpers
//

std::string common_prompt_enhancer_system_prompt(int32_t min_words, int32_t max_words) {
    std::string out = COMMON_LTX2_5_T2V_SYSTEM_PROMPT;
    const std::string band = std::to_string(min_words) + "-" + std::to_string(max_words);
    const std::string key  = "{{WORD_BAND}}";
    for (size_t at = out.find(key); at != std::string::npos; at = out.find(key, at + band.size())) {
        out.replace(at, key.size(), band);
    }
    return out;
}

int32_t common_prompt_enhancer_max_words_for_rows(int32_t connector_rows, int32_t headroom_percent) {
    // MEASURED ON THE SHIPPED CHECKPOINT (measured on reference checkpoint, three captions of
    // 213 / 369 / 582 words occupying 263 / 433 / 672 of 1024 connector rows):
    // rows = 27 + 1.11 * words, the constant being the register rows the
    // connector always emits. Solving for words at the row ceiling gives ~898.
    // `headroom_percent` is how much of the sequence to leave unused; a caption
    // that fills it exactly has no margin for a tokenizer that splits a word
    // into more pieces than the fit assumed.
    if (connector_rows <= 0) { return 0; }
    const double usable = (double) connector_rows * (100.0 - (double) headroom_percent) / 100.0;
    const double words  = (usable - 27.0) / 1.11;
    if (words <= 0.0) { return 0; }
    return (int32_t) words;
}

int32_t common_prompt_enhancer_word_count(const std::string & text) {
    int32_t n = 0;
    bool in_word = false;
    for (const char c : text) {
        const bool ws = (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v');
        if (ws) {
            in_word = false;
        } else if (!in_word) {
            in_word = true;
            n++;
        }
    }
    return n;
}

std::string common_prompt_enhancer_clean_response(const std::string & text) {
    // The reference translates a fixed set of code points:
    //   U+2018 U+2019 -> '   U+201C U+201D -> "   U+2014 U+2013 -> -
    //   U+00A0 -> ' '  U+2032 -> '           U+2212 -> -
    static const struct { const char * from; const char * to; } repl[] = {
        { "\xE2\x80\x98", "'" }, { "\xE2\x80\x99", "'" },
        { "\xE2\x80\x9C", "\"" }, { "\xE2\x80\x9D", "\"" },
        { "\xE2\x80\x94", "-" }, { "\xE2\x80\x93", "-" },
        { "\xC2\xA0",     " " }, { "\xE2\x80\xB2", "'" },
        { "\xE2\x88\x92", "-" },
    };

    std::string out = text;
    for (const auto & r : repl) {
        const size_t flen = strlen(r.from);
        size_t pos = 0;
        while ((pos = out.find(r.from, pos)) != std::string::npos) {
            out.replace(pos, flen, r.to);
            pos += strlen(r.to);
        }
    }

    // "drop leading non-letter characters which Gemma tends to insert". The
    // reference uses `str.isalpha()`, which is true for non-ASCII letters too;
    // a byte-wise `isalpha` would stop at the first ASCII letter INSIDE a
    // multi-byte sequence, so treat any byte >= 0x80 as a letter as well.
    for (size_t i = 0; i < out.size(); i++) {
        const unsigned char c = (unsigned char) out[i];
        if (c >= 0x80 || std::isalpha(c)) {
            return out.substr(i);
        }
    }
    return out;
}

std::string common_prompt_enhancer_single_paragraph(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    bool pending_space = false;
    for (const char c : text) {
        const bool ws = (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v');
        if (ws) {
            pending_space = !out.empty();
            continue;
        }
        if (pending_space) {
            out.push_back(' ');
            pending_space = false;
        }
        out.push_back(c);
    }
    return out;
}

std::string common_prompt_enhancer_clamp_words(const std::string & text, int32_t max_words) {
    if (max_words <= 0 || common_prompt_enhancer_word_count(text) <= max_words) {
        return text;
    }

    // Walk words, remembering the end offset of the last word that terminated a
    // sentence. Cutting mid-sentence would produce a caption the model was
    // never trained on in a different way, so a clamp that finds no boundary
    // returns the input untouched and lets the caller decide.
    int32_t words = 0;
    size_t  cut   = std::string::npos;
    size_t  i     = 0;
    while (i < text.size() && words < max_words) {
        while (i < text.size() && std::isspace((unsigned char) text[i])) { i++; }
        if (i >= text.size()) { break; }
        const size_t start = i;
        while (i < text.size() && !std::isspace((unsigned char) text[i])) { i++; }
        words++;
        // The word may end in '."' or '.)' -- scan back over trailing quotes
        // and brackets before testing for the terminator.
        size_t e = i;
        while (e > start) {
            const char c = text[e - 1];
            if (c == '"' || c == '\'' || c == ')' || c == ']') { e--; continue; }
            break;
        }
        if (e > start) {
            const char c = text[e - 1];
            if (c == '.' || c == '!' || c == '?') {
                cut = i;
            }
        }
    }

    if (cut == std::string::npos) {
        return text;
    }
    std::string out = text.substr(0, cut);
    while (!out.empty() && std::isspace((unsigned char) out.back())) { out.pop_back(); }
    return out;
}

common_prompt_enhancer_verdict common_prompt_enhancer_judge(const std::string & raw_output,
                                                            int32_t             min_words,
                                                            int32_t             max_words) {
    common_prompt_enhancer_verdict v;
    v.caption = common_prompt_enhancer_single_paragraph(
                    common_prompt_enhancer_clean_response(raw_output));
    v.words   = common_prompt_enhancer_word_count(v.caption);

    if (v.words > max_words) {
        const std::string clamped = common_prompt_enhancer_clamp_words(v.caption, max_words);
        const int32_t     cw      = common_prompt_enhancer_word_count(clamped);
        // Only take the clamp if it leaves a caption INSIDE the band -- both
        // ends. The `cw <= max_words` half is not redundant: clamp_words
        // returns its input UNTOUCHED when no sentence terminator falls inside
        // the budget, rather than cutting mid-sentence, so `cw` can come back
        // equal to the original over-long count. Testing only the floor (which
        // is what this did) then set `clamped = true` on a caption that had not
        // been clamped at all and was still over the ceiling -- a status that
        // asserted a clamp that never happened. Observed live: 242 words
        // reported as "clamped" against a 220-word ceiling.
        if (cw >= min_words && cw <= max_words) {
            v.caption = clamped;
            v.words   = cw;
            v.clamped = true;
        } else {
            // Either the clamp found no boundary, or it would have cut below
            // the floor. Keep the unclamped, in-style caption -- an over-long
            // caption beats one truncated mid-sentence -- but SAY SO.
            v.over_band = true;
        }
    }

    // THE FLOOR IS THE POINT. A caption below `min_words` is not an
    // enhancement -- it is a short prompt with extra steps, and passing it off
    // as one would silence the downstream short-caption warning as well.
    // The ceiling is a weaker constraint (see COMMON_PROMPT_ENHANCER_OVER_BAND)
    // but it still withholds `accept`, so the caller retries for an in-band
    // caption instead of taking the first over-long one.
    v.accept = v.words >= min_words && !v.over_band;
    return v;
}

//
// the model
//

struct common_prompt_enhancer {
    common_prompt_enhancer_params params;

    common_init_result_ptr        init;
    common_chat_templates_ptr     tmpls;

    llama_model *            model = nullptr;
    llama_context *          ctx   = nullptr;
    const llama_vocab *      vocab = nullptr;
};

struct common_prompt_enhancer * common_prompt_enhancer_init(const common_prompt_enhancer_params & params) {
    if (params.model_path.empty()) {
        return nullptr;
    }

    auto pe = std::make_unique<common_prompt_enhancer>();
    pe->params = params;

    common_params cp;
    cp.model.path      = params.model_path;
    cp.n_gpu_layers    = params.n_gpu_layers;
    cp.n_ctx           = params.n_ctx;
    cp.n_batch         = params.n_ctx;
    cp.n_ubatch        = params.n_ctx < 512 ? params.n_ctx : 512;
    cp.warmup          = false;
    cp.use_jinja       = true;
    const int32_t n_threads = params.n_threads > 0 ? params.n_threads : common_cpu_get_num_math();
    cp.cpuparams.n_threads       = n_threads;
    cp.cpuparams_batch.n_threads = n_threads;

    // `common_init_from_params` reports its own failure and returns a result
    // whose model() is null; it does not throw. Guard anyway -- a missing
    // enhancer must never take a generation down with it.
    try {
        pe->init = common_init_from_params(cp);
    } catch (const std::exception & e) {
        LOG_WRN("%s: prompt enhancer failed to load (%s); generation will use the raw prompt\n", __func__, e.what());
        return nullptr;
    }
    if (!pe->init || !pe->init->model() || !pe->init->context()) {
        LOG_WRN("%s: prompt enhancer model '%s' did not load; generation will use the raw prompt\n",
                __func__, params.model_path.c_str());
        return nullptr;
    }

    pe->model = pe->init->model();
    pe->ctx   = pe->init->context();
    pe->vocab = llama_model_get_vocab(pe->model);

    try {
        pe->tmpls = common_chat_templates_init(pe->model, "");
    } catch (const std::exception & e) {
        LOG_WRN("%s: prompt enhancer has no usable chat template (%s); generation will use the raw prompt\n",
                __func__, e.what());
        return nullptr;
    }
    if (!pe->tmpls) {
        LOG_WRN("%s: prompt enhancer has no usable chat template; generation will use the raw prompt\n", __func__);
        return nullptr;
    }

    return pe.release();
}

void common_prompt_enhancer_free(struct common_prompt_enhancer * pe) {
    delete pe;
}

// One greedy-or-sampled completion. Returns false on any decode failure.
static bool pe_generate(common_prompt_enhancer * pe,
                        const std::string      & rendered,
                        float                    temp,
                        uint32_t                 seed,
                        std::string            & out) {
    out.clear();

    // Every attempt starts from an empty KV cache: attempt N must not be
    // conditioned on attempt N-1's tokens, or the retries are a conversation
    // rather than independent draws.
    llama_memory_clear(llama_get_memory(pe->ctx), true);

    std::vector<llama_token> toks = common_tokenize(pe->vocab, rendered, /*add_special =*/ true, /*parse_special =*/ true);
    if (toks.empty()) {
        LOG_WRN("%s: the enhancer prompt tokenised to nothing\n", __func__);
        return false;
    }
    const int n_ctx = llama_n_ctx(pe->ctx);
    if ((int) toks.size() + pe->params.max_new_tokens > n_ctx) {
        LOG_WRN("%s: enhancer prompt (%zu tokens) + %d new tokens exceeds the %d-token context\n",
                __func__, toks.size(), pe->params.max_new_tokens, n_ctx);
        return false;
    }

    common_params_sampling sp;
    sp.seed                  = seed;
    sp.temp                  = temp;                              // <= 0 => greedy
    sp.top_k                 = temp > 0.0f ? 40   : 0;
    sp.top_p                 = temp > 0.0f ? 0.95f : 1.0f;
    sp.min_p                 = 0.0f;
    sp.penalty_repeat        = 1.0f;
    sp.no_repeat_ngram_size  = pe->params.no_repeat_ngram_size;    // reference: 5

    common_sampler * smpl = common_sampler_init(pe->model, sp);
    if (!smpl) {
        LOG_WRN("%s: could not initialise the enhancer sampler\n", __func__);
        return false;
    }
    std::unique_ptr<common_sampler, void(*)(common_sampler *)> smpl_guard(smpl, common_sampler_free);

    // `cur` outlives every batch that points at it, which
    // `llama_batch_get_one` requires -- it stores the pointer rather than
    // copying.
    llama_token cur   = 0;
    llama_batch batch = llama_batch_get_one(toks.data(), toks.size());
    for (int i = 0; i < pe->params.max_new_tokens; i++) {
        if (llama_decode(pe->ctx, batch) != 0) {
            LOG_WRN("%s: llama_decode failed inside the prompt enhancer\n", __func__);
            return false;
        }
        cur = common_sampler_sample(smpl, pe->ctx, -1);
        common_sampler_accept(smpl, cur, /*accept_grammar =*/ true);
        if (llama_vocab_is_eog(pe->vocab, cur)) {
            break;
        }
        out += common_token_to_piece(pe->ctx, cur);
        batch = llama_batch_get_one(&cur, 1);
    }
    return true;
}

common_prompt_enhancer_result common_prompt_enhance(struct common_prompt_enhancer * pe,
                                                   const std::string             & user_prompt) {
    common_prompt_enhancer_result res;
    res.caption = user_prompt;
    res.words   = common_prompt_enhancer_word_count(user_prompt);
    res.status  = COMMON_PROMPT_ENHANCER_FAILED;

    if (!pe) {
        return res;
    }

    // The message shape the reference builds (pipeline_ltx2.py:605-609):
    //   system: LTX2_5_T2V_DEFAULT_SYSTEM_PROMPT
    //   user:   "user prompt: {prompt}"
    // THE LENGTH NUDGE, and why it exists.
    //
    // The reference message pair alone is `user_msg(0)`. Measured on
    // gemma-4-E2B-it Q8_0, greedy, that produces 107 words for "a red sports
    // car on a snowy road" -- in style, but well under the 150-word floor the
    // system prompt itself asks for, so the band rule rejects it and the
    // generation falls back to the raw prompt. Attempt 0 keeps the reference
    // message verbatim so the reference configuration is what is tried first
    // and is what is reported when it works. Every later attempt appends an
    // explicit length instruction. This is a DEVIATION from the reference and
    // is deliberate: an enhancer whose output is always rejected is not an
    // enhancer.
    auto user_msg = [&](int attempt) {
        std::string s = "user prompt: " + user_prompt;
        if (attempt > 0) {
            s += "\n\nLENGTH REQUIREMENT: the caption must be a single paragraph of at least "
                 + std::to_string(pe->params.min_words) + " words and at most "
                 + std::to_string(pe->params.max_words) + " words. Keep expanding the visual detail, "
                 "the camera treatment and the soundscape until it is that long.";
        }
        return s;
    };

    auto render = [&](int attempt, std::string & out) -> bool {
        common_chat_templates_inputs tin;
        tin.use_jinja             = true;
        tin.add_generation_prompt = true;
        tin.enable_thinking       = false;
        common_chat_msg sys;
        sys.role    = "system";
        // THE BAND THE SYSTEM PROMPT ASKS FOR IS THE BAND WE JUDGE AGAINST.
        // The reference prompt hardcodes "roughly 150-220 words"; with a
        // configurable band, leaving that sentence fixed would tell the model
        // one thing and score it against another, and every caption would land
        // outside a widened band on the first attempt.
        sys.content = common_prompt_enhancer_system_prompt(pe->params.min_words, pe->params.max_words);
        common_chat_msg usr;
        usr.role    = "user";
        usr.content = user_msg(attempt);
        tin.messages = { sys, usr };
        try {
            out = common_chat_templates_apply(pe->tmpls.get(), tin).prompt.str();
        } catch (const std::exception & e) {
            LOG_WRN("%s: chat template failed (%s); falling back to the raw prompt\n", __func__, e.what());
            return false;
        }
        return true;
    };

    // The best SHORT candidate seen (longest below the floor) -- reported in the
    // rejection warning only, never used as a caption.
    std::string best;
    int32_t     best_words = 0;

    // The best OVER-BAND candidate seen: the one CLOSEST to the ceiling, i.e.
    // the shortest, which is the opposite direction from `best` above and is
    // why it cannot share that variable.
    std::string best_over;
    int32_t     best_over_words = 0;

    const int32_t attempts = std::max(1, pe->params.max_attempts);
    for (int32_t a = 0; a < attempts; a++) {
        // 0: reference exactly (greedy, seed 10, no nudge).
        // 1: greedy + the length nudge -- still deterministic.
        // 2+: nudge + resampling, because greedy has no second answer.
        const float    temp = (a <= 1) ? 0.0f : 1.0f;
        const uint32_t seed = pe->params.seed + (uint32_t) a;

        std::string rendered;
        if (!render(a, rendered)) {
            break;
        }
        if (pe->params.verbose && a == 0) {
            LOG_INF("%s: rendered enhancer prompt:\n%s\n", __func__, rendered.c_str());
        }

        std::string raw;
        if (!pe_generate(pe, rendered, temp, seed, raw)) {
            break;
        }
        res.attempts = a + 1;

        const auto v = common_prompt_enhancer_judge(raw, pe->params.min_words, pe->params.max_words);

        if (pe->params.verbose) {
            LOG_INF("%s: attempt %d (temp %.1f, seed %u): %d words, accept=%d clamped=%d over_band=%d\n",
                    __func__, a + 1, (double) temp, seed, v.words, (int) v.accept,
                    (int) v.clamped, (int) v.over_band);
        }

        if (v.over_band) {
            // Keep the least over-long one. Attempt 0 is the bare reference
            // message; attempts 1+ carry an explicit "at most max_words"
            // instruction, so a retry has a real chance of landing in band --
            // the same reason the too-short direction retries.
            if (best_over.empty() || v.words < best_over_words) {
                best_over       = v.caption;
                best_over_words = v.words;
            }
        } else if (v.words > best_words) {
            best       = v.caption;
            best_words = v.words;
        }

        if (v.accept) {
            res.enhanced = true;
            res.caption  = v.caption;
            res.words    = v.words;
            res.status   = v.clamped ? COMMON_PROMPT_ENHANCER_CLAMPED
                                     : (a == 0 ? COMMON_PROMPT_ENHANCER_OK
                                               : COMMON_PROMPT_ENHANCER_RESAMPLED);
            return res;
        }
    }

    // No attempt landed in band. If any of them was over the CEILING rather
    // than under the floor, use the least over-long one and label it honestly.
    //
    // WHY ACCEPT RATHER THAN REJECT, when the too-short direction rejects: the
    // two failures are not symmetric. A short caption is a short prompt with
    // extra steps -- using it would be strictly worse than the raw prompt AND
    // would silence the downstream short-caption warning. An over-long caption
    // is a complete LTX-2.5-style training caption that overshot a soft
    // ceiling ("roughly 150-220 words" in the model's own system prompt); the
    // measured alternative is a 17-word raw prompt, which is off-distribution
    // by a much wider margin. Truncating it mid-sentence is the third option
    // and is the one thing clamp_words deliberately refuses to do. So: accept,
    // and report OVER_BAND so that no caller ever reads "clamped" and concludes
    // the caption is inside the band.
    if (!best_over.empty()) {
        LOG_WRN("%s: the prompt enhancer produced %d words in %d attempt(s), above the %d-word "
                "ceiling, and no sentence boundary allowed a clamp into the band; using the "
                "over-long caption (status over_band)\n",
                __func__, best_over_words, res.attempts, pe->params.max_words);
        res.enhanced = true;
        res.caption  = best_over;
        res.words    = best_over_words;
        res.status   = COMMON_PROMPT_ENHANCER_OVER_BAND;
        return res;
    }

    // Nothing reached the band. REJECT: hand back the raw prompt so the
    // downstream short-caption warning still fires on a short caption, instead
    // of dressing a 40-word paragraph up as an LTX-2.5 training caption.
    LOG_WRN("%s: the prompt enhancer produced %d words in %d attempt(s), below the %d-word floor; "
            "generating from the RAW prompt instead\n",
            __func__, best_words, res.attempts, pe->params.min_words);
    res.enhanced = false;
    res.caption  = user_prompt;
    res.words    = common_prompt_enhancer_word_count(user_prompt);
    res.status   = res.attempts > 0 ? COMMON_PROMPT_ENHANCER_TOO_SHORT : COMMON_PROMPT_ENHANCER_FAILED;
    return res;
}
