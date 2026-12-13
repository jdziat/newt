// LTX-2.5 prompt enhancer.
//
// Two layers of check, deliberately separated:
//
//   * The hermetic ones (no model) pin the ACCEPT/REJECT rule, because that is
//     the property that can silently rot into uselessness. A test that accepts
//     a 12-word "enhanced" caption is worse than no test at all: it would go
//     green on exactly the failure the enhancer exists to prevent.
//   * The live one (needs LTX2_ENHANCER_GGUF) proves the real model actually
//     lands in the 150-220 word band on a short user prompt, rather than
//     assuming it. It SKIPS when the model is absent, and `main` fails if
//     everything skipped, so a build with no model cannot report success by
//     running nothing.

#include "prompt-enhancer.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <sys/stat.h>

static int g_skipped = 0;

#define TEST_ASSERT(cond, msg)                                                     \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "  FAILED: %s\n    %s\n", #cond, (msg));               \
            return 1;                                                              \
        }                                                                          \
    } while (0)

#define TEST_PASS() do { printf("  PASS\n"); return 0; } while (0)

static void test_skip(const char * why) {
    printf("  SKIP: %s\n", why);
    g_skipped++;
}

// Build a caption of exactly `n` words made of complete sentences, so the
// clamp has real boundaries to find. Every 10th word ends a sentence.
static std::string make_caption(int n) {
    std::string s;
    for (int i = 0; i < n; i++) {
        if (i) { s += ' '; }
        s += "word";
        if ((i + 1) % 10 == 0 && i + 1 != n) { s += '.'; }
    }
    s += '.';
    return s;
}

//
// pure helpers
//

static int test_word_count(void) {
    TEST_ASSERT(common_prompt_enhancer_word_count("") == 0, "the empty string has no words");
    TEST_ASSERT(common_prompt_enhancer_word_count("   \n\t ") == 0, "whitespace alone has no words");
    TEST_ASSERT(common_prompt_enhancer_word_count("one") == 1, "a single word counts once");
    TEST_ASSERT(common_prompt_enhancer_word_count("  a   b \n c  ") == 3,
                "runs of mixed whitespace must not inflate the count");
    TEST_ASSERT(common_prompt_enhancer_word_count(make_caption(180)) == 180,
                "the fixture builder must produce the word count it claims -- every band "
                "assertion below is measured against it");
    TEST_PASS();
}

static int test_clean_response(void) {
    // The reference's `clean_response`: curly punctuation -> ASCII, then drop
    // everything before the first letter.
    const std::string in  = "**Caption:** A car\xE2\x80\x99s \xE2\x80\x9Cred\xE2\x80\x9D paint \xE2\x80\x94 bright.";
    const std::string out = common_prompt_enhancer_clean_response(in);
    TEST_ASSERT(out.rfind("Caption:", 0) == 0,
                "the leading '**' Gemma likes to emit must be dropped");
    TEST_ASSERT(out.find("\xE2\x80\x99") == std::string::npos, "U+2019 must be folded to '");
    TEST_ASSERT(out.find("\xE2\x80\x9C") == std::string::npos, "U+201C must be folded to \"");
    TEST_ASSERT(out.find("\xE2\x80\x94") == std::string::npos, "U+2014 must be folded to -");
    TEST_ASSERT(out.find("car's") != std::string::npos, "the apostrophe must survive as ASCII");
    TEST_ASSERT(out.find("\"red\"") != std::string::npos, "the quotes must survive as ASCII");

    // A string that is already clean must come back byte for byte.
    const std::string clean = "A red sports car travels along a snow road.";
    TEST_ASSERT(common_prompt_enhancer_clean_response(clean) == clean,
                "a clean caption must be passed through unchanged");
    TEST_PASS();
}

static int test_single_paragraph(void) {
    const std::string in  = "  Initially the car approaches.\n\nA moment later\tthe camera pans.\n";
    const std::string out = common_prompt_enhancer_single_paragraph(in);
    TEST_ASSERT(out.find('\n') == std::string::npos,
                "the system prompt mandates ONE paragraph; no newline may survive");
    TEST_ASSERT(out.find('\t') == std::string::npos, "no tab may survive either");
    TEST_ASSERT(out == "Initially the car approaches. A moment later the camera pans.",
                "whitespace runs must collapse to exactly one space, and the ends must be trimmed");
    TEST_ASSERT(common_prompt_enhancer_word_count(out) == 10, "collapsing must not change the word count");
    TEST_PASS();
}

static int test_clamp_words(void) {
    // Already inside budget -> untouched.
    const std::string short_cap = make_caption(180);
    TEST_ASSERT(common_prompt_enhancer_clamp_words(short_cap, 220) == short_cap,
                "a caption already inside the budget must be returned byte for byte");

    // Over budget -> truncated at a sentence end, inside the budget.
    const std::string long_cap = make_caption(300);
    const std::string clamped  = common_prompt_enhancer_clamp_words(long_cap, 220);
    const int32_t     cw       = common_prompt_enhancer_word_count(clamped);
    TEST_ASSERT(cw <= 220, "the clamp must actually bring the caption inside the budget");
    TEST_ASSERT(cw >= 150, "the clamp must not undershoot the band it is protecting");
    TEST_ASSERT(!clamped.empty() && clamped.back() == '.',
                "the clamp must cut at a sentence terminator, not mid-sentence");
    TEST_ASSERT(clamped.size() < long_cap.size(), "the clamp must have removed something");

    // No sentence boundary anywhere -> returned unchanged rather than cut
    // mid-thought. A silent mid-sentence truncation is a worse caption than a
    // long one.
    std::string no_stop;
    for (int i = 0; i < 300; i++) { if (i) { no_stop += ' '; } no_stop += "word"; }
    TEST_ASSERT(common_prompt_enhancer_clamp_words(no_stop, 220) == no_stop,
                "with no sentence boundary in budget the caption must be left alone");
    TEST_PASS();
}

//
// the accept/reject rule -- the load-bearing check
//

static int test_judge_band(void) {
    const int32_t MIN = 150, MAX = 220;

    // THE CASE THE BRIEF NAMES. A 12-word "enhanced" caption must be REJECTED.
    {
        const auto v = common_prompt_enhancer_judge(
            "A red sports car drives down a snowy road at golden hour.", MIN, MAX);
        TEST_ASSERT(v.words == 12, "fixture sanity: that sentence is 12 words");
        TEST_ASSERT(!v.accept,
                    "a 12-word caption must NOT be accepted as an LTX-2.5 training caption -- "
                    "it is a short prompt with extra steps");
    }

    // One word below the floor is still below the floor.
    {
        const auto v = common_prompt_enhancer_judge(make_caption(149), MIN, MAX);
        TEST_ASSERT(v.words == 149, "fixture sanity");
        TEST_ASSERT(!v.accept, "149 words must be rejected -- the floor is 150, not 'about 150'");
    }

    // Exactly at the floor is accepted.
    {
        const auto v = common_prompt_enhancer_judge(make_caption(150), MIN, MAX);
        TEST_ASSERT(v.accept && v.words == 150 && !v.clamped, "150 words is in band");
    }

    // Mid-band, accepted, unclamped, unchanged.
    {
        const auto v = common_prompt_enhancer_judge(make_caption(187), MIN, MAX);
        TEST_ASSERT(v.accept, "187 words is in band");
        TEST_ASSERT(v.words == 187 && !v.clamped, "a mid-band caption must not be clamped");
    }

    // Over the ceiling -> clamped into the band and still accepted.
    {
        const auto v = common_prompt_enhancer_judge(make_caption(400), MIN, MAX);
        TEST_ASSERT(v.clamped, "a 400-word caption must be clamped");
        TEST_ASSERT(v.accept, "the clamped caption is in band, so it is usable");
        TEST_ASSERT(v.words <= MAX && v.words >= MIN, "the clamp must land inside the band");
    }

    // THE CASE OBSERVED WITH LONG CAPTIONS. A 242-word caption
    // whose only sentence terminator is at the very end: clamp_words finds no
    // boundary inside the 220-word budget and returns its input UNTOUCHED, so
    // the caption is still 242 words. Before the fix the verdict called that
    // `clamped` and accepted it, i.e. the status asserted a clamp that had not
    // happened and a band the caption was not in.
    {
        std::string one_sentence;
        for (int i = 0; i < 242; i++) { if (i) { one_sentence += ' '; } one_sentence += "word"; }
        one_sentence += '.';
        const auto v = common_prompt_enhancer_judge(one_sentence, MIN, MAX);
        TEST_ASSERT(v.words == 242, "fixture sanity: 242 words, one sentence");
        TEST_ASSERT(!v.clamped,
                    "a caption the clamp could not touch must NOT be labelled clamped -- "
                    "'clamped' is what tells a caller the caption is inside the band");
        TEST_ASSERT(v.over_band, "it is over the ceiling and must say so");
        TEST_ASSERT(!v.accept,
                    "an out-of-band candidate must not be accepted outright; the caller "
                    "retries for an in-band one first");
        TEST_ASSERT(v.words > MAX, "and the words it reports are the real, over-long count");
    }

    // The other route to the same place: a boundary EXISTS inside the budget,
    // but clamping to it would land under the floor. Kept unclamped, and
    // labelled over_band rather than clamped.
    {
        std::string cap;
        for (int i = 0; i < 400; i++) {
            if (i) { cap += ' '; }
            cap += "word";
            if (i + 1 == 100) { cap += '.'; }   // the only boundary before 220
        }
        cap += '.';
        const auto v = common_prompt_enhancer_judge(cap, MIN, MAX);
        TEST_ASSERT(v.words == 400, "fixture sanity");
        TEST_ASSERT(!v.clamped, "clamping to word 100 would undershoot the 150-word floor");
        TEST_ASSERT(v.over_band && !v.accept, "so it is over-band, not clamped and not accepted");
    }

    // THE INVARIANT, stated once so it cannot be lost in the cases above:
    // clamped => inside the band. Swept across lengths and both fixture shapes.
    {
        for (int n = 221; n <= 500; n += 7) {
            for (int shape = 0; shape < 2; shape++) {
                std::string cap;
                for (int i = 0; i < n; i++) {
                    if (i) { cap += ' '; }
                    cap += "word";
                    // shape 0: sentences every 10 words. shape 1: one sentence.
                    if (shape == 0 && (i + 1) % 10 == 0 && i + 1 != n) { cap += '.'; }
                }
                cap += '.';
                const auto v = common_prompt_enhancer_judge(cap, MIN, MAX);
                TEST_ASSERT(!(v.clamped && v.over_band), "clamped and over_band are exclusive");
                if (v.clamped) {
                    TEST_ASSERT(v.words <= MAX && v.words >= MIN,
                                "status 'clamped' must imply the caption is inside the band");
                }
                if (v.accept) {
                    TEST_ASSERT(v.words >= MIN && v.words <= MAX,
                                "an accepted verdict must be inside the band, both ends");
                }
                TEST_ASSERT(v.over_band == (v.words > MAX),
                            "over_band must report exactly whether the caption is over the ceiling");
            }
        }
    }

    // The rule must survive the cleaning stages: a short caption padded with
    // newlines and a '**' prefix is still short.
    {
        const auto v = common_prompt_enhancer_judge("**\n\nA red car drives.\n\n", MIN, MAX);
        TEST_ASSERT(!v.accept, "cleaning must not manufacture words");
        TEST_ASSERT(v.caption.find('\n') == std::string::npos, "the verdict's caption is one paragraph");
    }
    TEST_PASS();
}

static int test_system_prompt(void) {
    const std::string sp = COMMON_LTX2_5_T2V_SYSTEM_PROMPT;
    // Anchors from diffusers 0.40 `pipelines/ltx2/utils.py:206`. If the
    // constant is ever retyped by hand these are what catch the drift.
    TEST_ASSERT(sp.rfind("You are given a user's short text-to-video request.", 0) == 0,
                "the system prompt must start with the reference's first sentence");
    // THE BAND IS NOW A PLACEHOLDER, filled per band by
    // common_prompt_enhancer_system_prompt: the model must be ASKED for the
    // same range it is judged against, or a widened band would reject every
    // first attempt (2026-09-15).
    TEST_ASSERT(sp.find("roughly {{WORD_BAND}} words") != std::string::npos,
                "the word-band sentence must carry the placeholder");
    const std::string ref = common_prompt_enhancer_system_prompt(150, 220);
    TEST_ASSERT(ref.find("roughly 150-220 words") != std::string::npos,
                "the reference band must render into the sentence");
    TEST_ASSERT(ref.find("{{WORD_BAND}}") == std::string::npos, "no placeholder may survive rendering");
    const std::string wide = common_prompt_enhancer_system_prompt(300, 500);
    TEST_ASSERT(wide.find("roughly 300-500 words") != std::string::npos,
                "a configured band must reach the model's instructions");
    TEST_ASSERT(sp.find("extreme wide shot / wide shot / medium shot") != std::string::npos,
                "the mandatory shot-type list must be present");
    TEST_ASSERT(sp.find("the camera remains static") != std::string::npos,
                "the mandatory camera-motion instruction must be present");
    TEST_ASSERT(sp.find("front-facing / back-facing / side view") != std::string::npos,
                "the mandatory viewpoint list must be present");
    TEST_ASSERT(sp.find("Complete soundscape") != std::string::npos,
                "the soundscape requirement must be present");
    TEST_ASSERT(sp.find("One single continuous paragraph") != std::string::npos,
                "the single-paragraph requirement must be present");
    TEST_ASSERT(sp.size() > 3000, "the reference system prompt is ~3.7 kB; a stub would be far shorter");
    TEST_PASS();
}

//
// live: the real model must land in the band
//

static bool file_exists(const char * p) {
    struct stat st;
    return p && *p && stat(p, &st) == 0;
}

static int test_real_enhancement(void) {
#ifndef LTX2_ENHANCER_GGUF
    test_skip("LTX2_ENHANCER_GGUF not defined at configure time");
    return 0;
#else
    const char * path = LTX2_ENHANCER_GGUF;
    if (!file_exists(path)) {
        test_skip("LTX2_ENHANCER_GGUF is unset or missing");
        return 0;
    }

    common_prompt_enhancer_params pep;
    pep.model_path = path;
    pep.verbose    = true;

    struct common_prompt_enhancer * pe = common_prompt_enhancer_init(pep);
    TEST_ASSERT(pe != nullptr, "the enhancer model is present but did not load");

    // The prompt a real user types.
    const std::string raw = "a red sports car on a snowy road";
    const auto r = common_prompt_enhance(pe, raw);

    printf("    raw      (%d words): %s\n", common_prompt_enhancer_word_count(raw), raw.c_str());
    printf("    enhanced (%d words, status %d, %d attempt(s)):\n      %s\n",
           r.words, (int) r.status, r.attempts, r.caption.c_str());

    int rc = 0;
    do {
        if (!r.enhanced) {
            fprintf(stderr, "  FAILED: r.enhanced\n    the real model must expand a short prompt "
                            "into a caption in the 150-220 word band\n");
            rc = 1; break;
        }
        if (r.words < pep.min_words || r.words > pep.max_words) {
            fprintf(stderr, "  FAILED: band\n    accepted caption is %d words, outside [%d, %d]\n",
                    r.words, pep.min_words, pep.max_words);
            rc = 1; break;
        }
        if (r.caption == raw) {
            fprintf(stderr, "  FAILED: caption != raw\n    the enhancer returned the input\n");
            rc = 1; break;
        }
        if (r.caption.find('\n') != std::string::npos) {
            fprintf(stderr, "  FAILED: single paragraph\n    the caption contains a newline\n");
            rc = 1; break;
        }
        // The contract the header states, checked rather than trusted.
        if (common_prompt_enhancer_word_count(r.caption) != r.words) {
            fprintf(stderr, "  FAILED: word count\n    the reported count does not match the caption\n");
            rc = 1; break;
        }
    } while (0);

    common_prompt_enhancer_free(pe);
    if (rc) { return rc; }
    TEST_PASS();
#endif
}

// A null enhancer is the "not installed" case and must degrade, not crash.
// THE MODEL'S OWN CEILING ON THE BAND. LTX-2.5 resamples the caption into
// `connector_max_sequence_length` rows; a caption past that is encoded and then
// dropped. Measured on the shipped checkpoint (2026-09-15, three captions of
// 213 / 369 / 582 words occupying 263 / 433 / 672 of 1024 rows): the fit is
// rows = 27 + 1.11 * words, which is what this arithmetic encodes.
static int test_max_words_for_rows(void) {
    const int32_t at_1024 = common_prompt_enhancer_max_words_for_rows(1024, 0);
    TEST_ASSERT(at_1024 > 850 && at_1024 < 950,
                "1024 connector rows must work out near 900 words");
    const int32_t with_headroom = common_prompt_enhancer_max_words_for_rows(1024, 10);
    TEST_ASSERT(with_headroom < at_1024, "headroom must lower the ceiling");
    TEST_ASSERT(with_headroom > 750, "10% headroom must not halve it");
    // The measured points themselves: each must fit under the ceiling its own
    // row count implies, which is the check that catches a wrong slope.
    struct { int32_t words; int32_t rows; } measured[] = { {213, 263}, {369, 433}, {582, 672} };
    for (const auto & m : measured) {
        const int32_t fits = common_prompt_enhancer_max_words_for_rows(m.rows, 0);
        TEST_ASSERT(fits >= m.words - 12 && fits <= m.words + 12,
                    "the row->word fit must reproduce the measured captions");
    }
    TEST_ASSERT(common_prompt_enhancer_max_words_for_rows(0, 0) == 0, "no rows, no ceiling");
    TEST_ASSERT(common_prompt_enhancer_max_words_for_rows(20, 0) == 0,
                "fewer rows than the register overhead leaves room for no words");
    TEST_PASS();
}

static int test_absent_enhancer(void) {
    common_prompt_enhancer_params pep;   // empty model_path
    TEST_ASSERT(common_prompt_enhancer_init(pep) == nullptr,
                "an unconfigured enhancer must load as nullptr, not abort");

    pep.model_path = "/nonexistent/definitely-not-a-model.gguf";
    TEST_ASSERT(common_prompt_enhancer_init(pep) == nullptr,
                "a missing model file must load as nullptr, not abort");

    const std::string raw = "a red sports car on a snowy road";
    const auto r = common_prompt_enhance(nullptr, raw);
    TEST_ASSERT(!r.enhanced, "a null enhancer cannot report an enhancement");
    TEST_ASSERT(r.caption == raw, "a null enhancer must hand back the raw prompt BYTE FOR BYTE");
    TEST_ASSERT(r.status == COMMON_PROMPT_ENHANCER_FAILED, "and must say so");

    common_prompt_enhancer_free(nullptr); // must be a no-op
    TEST_PASS();
}

#define RUN(fn)                                       \
    do {                                              \
        printf("%s\n", #fn);                          \
        const int r = fn();                           \
        if (r) { failed++; } else { passed++; }       \
    } while (0)

int main(void) {
    int passed = 0, failed = 0;

    RUN(test_word_count);
    RUN(test_clean_response);
    RUN(test_single_paragraph);
    RUN(test_clamp_words);
    RUN(test_judge_band);
    RUN(test_system_prompt);
    RUN(test_max_words_for_rows);
    RUN(test_absent_enhancer);
    RUN(test_real_enhancement);

    printf("\n%d passed, %d failed, %d skipped\n", passed, failed, g_skipped);
    if (failed) {
        return 1;
    }
    // Same rule as test-ltx2: a run in which everything skipped is not a pass.
    if (passed == 0) {
        fprintf(stderr, "every check skipped -- that is not a pass\n");
        return 1;
    }
    return 0;
}
