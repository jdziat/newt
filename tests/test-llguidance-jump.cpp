#include "sampling.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (cond) {                                                              \
            ++g_pass;                                                            \
        } else {                                                                 \
            ++g_fail;                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        }                                                                        \
    } while (0)

// Build a clean synthetic BPE-like piece vocabulary covering JSON punctuation, tool-call keys,
// identifiers, digits, booleans, and single-char fallback pieces + EOS.
static std::vector<std::string> build_test_vocab(llama_token & out_eos) {
    std::vector<std::string> pieces = {
        "<eos>",           // 0 (EOS)
        "{",               // 1
        "}",               // 2
        "\"",              // 3
        ":",               // 4
        ",",               // 5
        "{\"",             // 6
        "\":\"",           // 7
        "\",\"",           // 8
        "\":",             // 9
        "\"}",             // 10
        "}}",              // 11
        "name",            // 12
        "get_weather",     // 13
        "arguments",       // 14
        "location",        // 15
        "unit",            // 16
        "days",            // 17
        "celsius",         // 18
        "fahrenheit",      // 19
        "Tokyo",           // 20
        "Paris",           // 21
        "true",            // 22
        "false",           // 23
        "tr",              // 24
        "ue",              // 25
        "fa",              // 26
        "lse",             // 27
        "ok",              // 28
        "3",               // 29
        "7",               // 30
        "42",              // 31
        "0",               // 32
        "-",               // 33
        "cel",             // 34
        "sius",            // 35
        "fah",             // 36
        "renheit",         // 37
        "{\"",             // 38 (duplicate not needed, keep clean distinct pieces below)
    };
    pieces.pop_back(); // remove duplicate

    // Ensure every printable ASCII character has a single-byte fallback token
    for (int c = 32; c < 127; ++c) {
        std::string s(1, static_cast<char>(c));
        bool exists = false;
        for (const auto & p : pieces) {
            if (p == s) {
                exists = true;
                break;
            }
        }
        if (!exists) {
            pieces.push_back(std::move(s));
        }
    }

    out_eos = 0;
    return pieces;
}

static std::vector<bool> compute_allowed_mask(llama_sampler * smpl, size_t n_vocab) {
    std::vector<llama_token_data> data(n_vocab);
    for (size_t i = 0; i < n_vocab; ++i) {
        data[i] = { static_cast<llama_token>(i), 0.0f, 0.0f };
    }
    llama_token_data_array arr = { data.data(), data.size(), -1, false };
    llama_sampler_apply(smpl, &arr);

    std::vector<bool> mask(n_vocab, false);
    for (size_t i = 0; i < n_vocab; ++i) {
        mask[i] = std::isfinite(data[i].logit) && data[i].logit > -1e20f;
    }
    return mask;
}

static std::string detok(const std::vector<std::string> & vocab, const std::vector<llama_token> & toks) {
    std::string out;
    for (llama_token t : toks) {
        if (t >= 0 && static_cast<size_t>(t) < vocab.size()) {
            out += vocab[static_cast<size_t>(t)];
        }
    }
    return out;
}

static llama_token find_tok(const std::vector<std::string> & vocab, const std::string & piece) {
    for (size_t i = 0; i < vocab.size(); ++i) {
        if (vocab[i] == piece) {
            return static_cast<llama_token>(i);
        }
    }
    return LLAMA_TOKEN_NULL;
}

// 1. Jump-Forward deterministic JSON / tool-call boilerplate extraction + multi-token batch injection equivalence
static void test_jump_forward_and_batch_equivalence() {
    std::printf("--- [1] Jump-Forward deterministic JSON/tool boilerplate extraction & batch equivalence ---\n");

    llama_token eos = 0;
    const auto vocab = build_test_vocab(eos);

    const std::string tool_schema = R"({
        "type": "object",
        "properties": {
            "name": { "const": "get_weather" },
            "arguments": {
                "type": "object",
                "properties": {
                    "location": { "type": "string" },
                    "unit": { "enum": ["celsius", "fahrenheit"] },
                    "days": { "type": "integer" }
                },
                "required": ["location", "unit", "days"]
            }
        },
        "required": ["name", "arguments"]
    })";

    llama_sampler * smpl_ff  = llama_sampler_init_llg_from_pieces(vocab, eos, "json_schema", tool_schema.c_str());
    llama_sampler * smpl_ref = llama_sampler_init_llg_from_pieces(vocab, eos, "json_schema", tool_schema.c_str());
    CHECK(smpl_ff != nullptr && smpl_ref != nullptr, "llg PDA samplers initialized");
    CHECK(llama_sampler_is_llg(smpl_ff), "llama_sampler_is_llg returns true");

    // At initial state, the entire tool header `{"name":"get_weather","arguments":{"location":"` is deterministic!
    const auto ff0 = llama_sampler_llg_compute_ff_tokens(smpl_ff, 64);
    const std::string ff0_str = detok(vocab, ff0);
    std::printf("  FF header (%zu tokens): %s\n", ff0.size(), ff0_str.c_str());
    CHECK(ff0.size() >= 4, "multi-token deterministic JSON tool-call header extracted in 1 call");
    CHECK(ff0_str == "{\"name\":\"get_weather\",\"arguments\":{\"location\":\"",
          "exact deterministic tool-call boilerplate prefix extracted");

    // Verify compute_ff_tokens did NOT mutate sampler state: calling it twice yields identical tokens
    const auto ff0_repeat = llama_sampler_llg_compute_ff_tokens(smpl_ff, 64);
    CHECK(ff0_repeat == ff0, "compute_ff_tokens is side-effect free");

    // Batch-inject ff0 into smpl_ff, and step token-by-token on smpl_ref, verifying every token is valid
    for (llama_token tok : ff0) {
        const auto m_ref = compute_allowed_mask(smpl_ref, vocab.size());
        CHECK(m_ref[static_cast<size_t>(tok)], "each FF token is valid under reference mask");
        llama_sampler_accept(smpl_ref, tok);
        llama_sampler_accept(smpl_ff, tok);
    }

    // Now at free string `location`: masks must be identical, and FF must return empty (non-deterministic!)
    CHECK(compute_allowed_mask(smpl_ff, vocab.size()) == compute_allowed_mask(smpl_ref, vocab.size()),
          "mask after batch FF injection matches exact 1-by-1 reference");
    CHECK(llama_sampler_llg_compute_ff_tokens(smpl_ff, 64).empty(),
          "no FF tokens emitted inside free string body");

    // Model emits `"Tokyo"` then closing `"`
    const llama_token tok_tokyo = find_tok(vocab, "Tokyo");
    const llama_token tok_quote = find_tok(vocab, "\"");
    CHECK(tok_tokyo != LLAMA_TOKEN_NULL && tok_quote != LLAMA_TOKEN_NULL, "found Tokyo and quote tokens");

    llama_sampler_accept(smpl_ff, tok_tokyo);
    llama_sampler_accept(smpl_ref, tok_tokyo);
    llama_sampler_accept(smpl_ff, tok_quote);
    llama_sampler_accept(smpl_ref, tok_quote);

    // Immediately after closing `"`, the boilerplate `,"unit":"` (including common enum quote!) is forced!
    const auto ff1 = llama_sampler_llg_compute_ff_tokens(smpl_ff, 64);
    const std::string ff1_str = detok(vocab, ff1);
    std::printf("  FF mid-object (%zu tokens): %s\n", ff1.size(), ff1_str.c_str());
    CHECK(ff1_str == ",\"unit\":\"", "exact mid-object boilerplate + enum common prefix extracted");
    for (llama_token tok : ff1) {
        llama_sampler_accept(smpl_ff, tok);
        llama_sampler_accept(smpl_ref, tok);
    }

    // Model picks prefix `"cel"` -> remaining `"sius"` AND `","days":` are now 100% deterministically forced!
    const llama_token tok_cel = find_tok(vocab, "cel");
    CHECK(tok_cel != LLAMA_TOKEN_NULL, "found cel token");
    llama_sampler_accept(smpl_ff, tok_cel);
    llama_sampler_accept(smpl_ref, tok_cel);

    const auto ff2 = llama_sampler_llg_compute_ff_tokens(smpl_ff, 64);
    const std::string ff2_str = detok(vocab, ff2);
    std::printf("  FF enum-completion + next-key (%zu tokens): %s\n", ff2.size(), ff2_str.c_str());
    CHECK(ff2_str == "sius\",\"days\":", "enum suffix + next JSON key extracted in one FF batch");
    for (llama_token tok : ff2) {
        llama_sampler_accept(smpl_ff, tok);
        llama_sampler_accept(smpl_ref, tok);
    }

    // Model emits integer `"7"`, then closing `}` -> remaining `}` is forced, then EOS allowed!
    const llama_token tok_7     = find_tok(vocab, "7");
    const llama_token tok_close = find_tok(vocab, "}");
    llama_sampler_accept(smpl_ff, tok_7);
    llama_sampler_accept(smpl_ref, tok_7);
    llama_sampler_accept(smpl_ff, tok_close);
    llama_sampler_accept(smpl_ref, tok_close);

    const auto ff3 = llama_sampler_llg_compute_ff_tokens(smpl_ff, 64);
    CHECK(detok(vocab, ff3) == "}", "final closing brace fast-forwarded");
    for (llama_token tok : ff3) {
        llama_sampler_accept(smpl_ff, tok);
        llama_sampler_accept(smpl_ref, tok);
    }

    const auto mask_end_ff  = compute_allowed_mask(smpl_ff, vocab.size());
    const auto mask_end_ref = compute_allowed_mask(smpl_ref, vocab.size());
    CHECK(mask_end_ff == mask_end_ref, "final masks identical between FF batch injection and reference");
    CHECK(mask_end_ff[static_cast<size_t>(eos)], "EOS token allowed at valid JSON completion");

    llama_sampler_free(smpl_ff);
    llama_sampler_free(smpl_ref);
}

// 2. Speculative rollback(n): accept 2 of 5 drafted tokens -> rewind 3 -> next mask matches exact non-speculative reference!
static void test_speculative_rollback_exact_mask() {
    std::printf("--- [2] Speculative rollback(n): accept 2 of 5 -> rewind 3 -> exact mask parity ---\n");

    llama_token eos = 0;
    const auto vocab = build_test_vocab(eos);

    const std::string schema = R"({
        "type": "object",
        "properties": {
            "location": { "type": "string" },
            "unit": { "enum": ["celsius", "fahrenheit"] },
            "ok": { "type": "boolean" }
        },
        "required": ["location", "unit", "ok"]
    })";

    llama_sampler * smpl_spec = llama_sampler_init_llg_from_pieces(vocab, eos, "json_schema", schema.c_str());
    llama_sampler * smpl_ref  = llama_sampler_init_llg_from_pieces(vocab, eos, "json_schema", schema.c_str());
    CHECK(smpl_spec != nullptr && smpl_ref != nullptr, "samplers created for rollback test");

    // Advance both past the initial header `{"location":"`
    const auto hdr = llama_sampler_llg_compute_ff_tokens(smpl_spec, 32);
    CHECK(detok(vocab, hdr) == "{\"location\":\"", "header matches");
    for (llama_token t : hdr) {
        llama_sampler_accept(smpl_spec, t);
        llama_sampler_accept(smpl_ref, t);
    }

    // Speculatively draft & accept 5 tokens: ["Tokyo", "\"", ",\"", "unit", "\":\""]
    // (or ["Tokyo", "\"", ",", "\"", "unit"]) -> accept first 2 on reference, reject last 3!
    const std::vector<llama_token> drafted5 = {
        find_tok(vocab, "Tokyo"), // 0 (ACCEPTED)
        find_tok(vocab, "\""),    // 1 (ACCEPTED)
        find_tok(vocab, ","),     // 2 (REJECTED)
        find_tok(vocab, "\""),    // 3 (REJECTED)
        find_tok(vocab, "unit"),  // 4 (REJECTED)
    };
    for (llama_token t : drafted5) {
        CHECK(t != LLAMA_TOKEN_NULL, "draft token found in vocab");
    }

    // Reference accepts only the first 2 tokens
    llama_sampler_accept(smpl_ref, drafted5[0]);
    llama_sampler_accept(smpl_ref, drafted5[1]);
    const auto ref_mask_after_2 = compute_allowed_mask(smpl_ref, vocab.size());

    // Speculative sampler accepts all 5 drafted tokens
    for (llama_token t : drafted5) {
        llama_sampler_accept(smpl_spec, t);
    }
    const auto spec_mask_at_5 = compute_allowed_mask(smpl_spec, vocab.size());
    CHECK(spec_mask_at_5 != ref_mask_after_2, "state at 5 drafted tokens differs from state at 2 tokens");

    // Roll back 3 rejected draft tokens -> must restore exact state at 2 accepted tokens!
    CHECK(llama_sampler_llg_rollback(smpl_spec, 3), "rollback(3) succeeded");
    const auto spec_mask_after_rb = compute_allowed_mask(smpl_spec, vocab.size());
    CHECK(spec_mask_after_rb == ref_mask_after_2,
          "mask after rollback(3) matches exact non-speculative reference bit-for-bit!");

    // Also test deep rollback across value boundaries (including enum + boolean branching!)
    const auto mid_ff = llama_sampler_llg_compute_ff_tokens(smpl_spec, 32);
    CHECK(detok(vocab, mid_ff) == ",\"unit\":\"", "FF after rollback produces exact expected boilerplate");
    for (llama_token t : mid_ff) {
        llama_sampler_accept(smpl_spec, t);
        llama_sampler_accept(smpl_ref, t);
    }

    // Save reference mask right before choosing enum branch ("celsius" vs "fahrenheit")
    const auto ref_enum_mask = compute_allowed_mask(smpl_ref, vocab.size());
    CHECK(ref_enum_mask[static_cast<size_t>(find_tok(vocab, "celsius"))] &&
          ref_enum_mask[static_cast<size_t>(find_tok(vocab, "fahrenheit"))],
          "both enum branches initially allowed");

    // Speculatively take "celsius", then `","ok":`, then `"true"`, then `}` (4 tokens)
    const std::vector<llama_token> wrong_branch = {
        find_tok(vocab, "celsius"),
        find_tok(vocab, "\",\""),
        find_tok(vocab, "ok"),
        find_tok(vocab, "\":"),
        find_tok(vocab, "true"),
    };
    for (llama_token t : wrong_branch) {
        llama_sampler_accept(smpl_spec, t);
    }
    CHECK(llama_sampler_llg_rollback(smpl_spec, wrong_branch.size()), "rollback(5) across enum+boolean succeeded");
    CHECK(compute_allowed_mask(smpl_spec, vocab.size()) == ref_enum_mask,
          "enum choice mask bit-for-bit identical after rollback(5)");

    // Now take the alternative branch ("fahrenheit") and complete the JSON cleanly!
    llama_sampler_accept(smpl_spec, find_tok(vocab, "fahrenheit"));
    const auto tail_ff = llama_sampler_llg_compute_ff_tokens(smpl_spec, 32);
    CHECK(detok(vocab, tail_ff) == "\",\"ok\":", "FF after alternative enum branch exact");
    for (llama_token t : tail_ff) {
        llama_sampler_accept(smpl_spec, t);
    }
    llama_sampler_accept(smpl_spec, find_tok(vocab, "fa"));
    const auto bool_ff = llama_sampler_llg_compute_ff_tokens(smpl_spec, 32);
    CHECK(detok(vocab, bool_ff) == "lse}", "boolean suffix + closing brace fast-forwarded");
    for (llama_token t : bool_ff) {
        llama_sampler_accept(smpl_spec, t);
    }
    CHECK(compute_allowed_mask(smpl_spec, vocab.size())[static_cast<size_t>(eos)],
          "EOS allowed after rollback + alternate branch completion");

    // Rollback beyond history depth returns false cleanly without crashing
    CHECK(!llama_sampler_llg_rollback(smpl_spec, 9999), "over-rollback safely rejected");

    llama_sampler_free(smpl_spec);
    llama_sampler_free(smpl_ref);
}

// 3. LLAMA_LLG_JUMP_FORWARD=0 escape hatch verification
static void test_jump_forward_env_escape_hatch() {
    std::printf("--- [3] LLAMA_LLG_JUMP_FORWARD=0 escape hatch ---\n");

    unsetenv("LLAMA_LLG_JUMP_FORWARD");
    CHECK(common_llg_jump_forward_enabled(), "Jump-Forward enabled by default");

    setenv("LLAMA_LLG_JUMP_FORWARD", "0", 1);
    CHECK(!common_llg_jump_forward_enabled(), "LLAMA_LLG_JUMP_FORWARD=0 disables Jump-Forward");

    setenv("LLAMA_LLG_JUMP_FORWARD", "false", 1);
    CHECK(!common_llg_jump_forward_enabled(), "LLAMA_LLG_JUMP_FORWARD=false disables Jump-Forward");

    setenv("LLAMA_LLG_JUMP_FORWARD", "1", 1);
    CHECK(common_llg_jump_forward_enabled(), "LLAMA_LLG_JUMP_FORWARD=1 re-enables Jump-Forward");

    unsetenv("LLAMA_LLG_JUMP_FORWARD");
}

// 4. common_sampler GBNF rollback gating (0 clones when non-speculative), O(1) circular ring wrap,
//    rollback(n) exact GBNF mask parity, and common_sampler_copy (no historical snapshot deep-clone).
static void test_common_sampler_gbnf_rollback_ring_and_gating() {
    std::printf("--- [4] common_sampler GBNF rollback gating, O(1) ring wrap & copy without history clone ---\n");

    const std::filesystem::path vocab_path =
            std::filesystem::path(__FILE__).parent_path().parent_path() / "models" / "ggml-vocab-llama-bpe.gguf";
    CHECK(std::filesystem::exists(vocab_path), "ggml-vocab-llama-bpe.gguf exists");

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_path.string().c_str(), mparams);
    CHECK(model != nullptr, "vocab-only model loaded");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    CHECK(vocab != nullptr, "vocab retrieved");

    // GBNF grammar allowing arbitrary digit runs inside {"n": <digits>}, so we can push > 70 tokens
    const std::string gbnf = R"(root ::= "{\"n\":" [0-9]+ ",\"ok\":" ("true" | "false") "}")";

    common_params_sampling sp;
    sp.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, gbnf);
    sp.temp    = 0.0f;

    // (A) Non-speculative default: enable_rollback == false -> ZERO GBNF history snapshots cloned!
    common_sampler * smpl_nonspec = common_sampler_init(model, sp);
    CHECK(smpl_nonspec != nullptr, "non-speculative GBNF common_sampler created");
    CHECK(!common_sampler_is_rollback_enabled(smpl_nonspec), "enable_rollback defaults to false");

    const auto toks_prefix = common_tokenize(vocab, "{\"n\":12345", /*add_special=*/ false, /*parse_special=*/ false);
    CHECK(toks_prefix.size() >= 3, "prefix tokenized");
    for (llama_token t : toks_prefix) {
        common_sampler_accept(smpl_nonspec, t, /*is_generated=*/ true);
    }
    CHECK(common_sampler_rollback_history_size(smpl_nonspec) == 0,
          "non-speculative common_sampler_accept performs 0 GBNF history clones");
    common_sampler_free(smpl_nonspec);

    // (B) Speculative mode: enable_rollback == true -> O(1) ring buffer caps cleanly at 64 + exact rollback(n)
    common_sampler * smpl_spec = common_sampler_init(model, sp);
    common_sampler * smpl_ref  = common_sampler_init(model, sp);
    CHECK(smpl_spec != nullptr && smpl_ref != nullptr, "speculative & reference GBNF samplers created");
    common_sampler_set_rollback_enabled(smpl_spec, true);
    CHECK(common_sampler_is_rollback_enabled(smpl_spec), "enable_rollback enabled");

    // Push 75 tokens (wrapping the 64-entry circular ring buffer in O(1))
    const auto tok_open = common_tokenize(vocab, "{\"n\":", false, false);
    const auto tok_dig  = common_tokenize(vocab, "1", false, false);
    CHECK(tok_dig.size() == 1, "single digit token");
    for (llama_token t : tok_open) {
        common_sampler_accept(smpl_spec, t, true);
        common_sampler_accept(smpl_ref,  t, true);
    }
    for (int i = 0; i < 72; ++i) {
        common_sampler_accept(smpl_spec, tok_dig[0], true);
        common_sampler_accept(smpl_ref,  tok_dig[0], true);
    }
    CHECK(common_sampler_rollback_history_size(smpl_spec) == 64,
          "O(1) circular ring buffer stays strictly bounded at 64 entries after wrap-around");

    // Now advance ref by 2 tokens (",\"ok\":") and spec by 5 tokens (",\"ok\":true}") then rollback(3)!
    const auto toks_5 = common_tokenize(vocab, ",\"ok\":true}", false, false);
    CHECK(toks_5.size() >= 5, "at least 5 tokens for rollback test");
    const size_t n_acc_ref = 2;
    const size_t n_draft_5 = 5;
    for (size_t i = 0; i < n_acc_ref; ++i) {
        common_sampler_accept(smpl_ref, toks_5[i], true);
    }
    for (size_t i = 0; i < n_draft_5; ++i) {
        common_sampler_accept(smpl_spec, toks_5[i], true);
    }

    const size_t hist_before_rb = common_sampler_rollback_history_size(smpl_spec);
    CHECK(common_sampler_rollback(smpl_spec, n_draft_5 - n_acc_ref), "GBNF common_sampler_rollback(3) succeeded");
    CHECK(common_sampler_rollback_history_size(smpl_spec) == hist_before_rb - (n_draft_5 - n_acc_ref),
          "GBNF rollback ring count decremented by 3");

    // Compare grammar masks across a representative 512-token probe set (digits, JSON punct, letters, EOS)
    std::vector<llama_token> probe_toks;
    for (const char * piece : { ",", "\"", "ok", ":", "true", "false", "}", "0", "9", "x", "{" }) {
        auto ids = common_tokenize(vocab, piece, false, false);
        for (llama_token id : ids) {
            probe_toks.push_back(id);
        }
    }
    for (llama_token id = 0; id < 256 && id < llama_vocab_n_tokens(vocab); ++id) {
        probe_toks.push_back(id);
    }
    probe_toks.push_back(llama_vocab_eos(vocab));

    auto get_mask = [&](common_sampler * s) {
        std::vector<llama_token_data> td(probe_toks.size());
        for (size_t i = 0; i < probe_toks.size(); ++i) {
            td[i] = { probe_toks[i], 0.0f, 0.0f };
        }
        llama_token_data_array arr = { td.data(), td.size(), -1, false };
        common_sampler_apply_grammar(s, &arr);
        std::vector<bool> m(probe_toks.size());
        for (size_t i = 0; i < probe_toks.size(); ++i) {
            m[i] = std::isfinite(td[i].logit) && td[i].logit > -1e20f;
        }
        return m;
    };

    const auto mask_ref  = get_mask(smpl_ref);
    const auto mask_spec = get_mask(smpl_spec);
    CHECK(mask_spec == mask_ref, "GBNF mask after common_sampler_rollback(3) matches reference bit-for-bit");

    // (C) common_sampler_copy(src, dst) MUST NOT deep-clone historical snapshots (0 history in dst)
    //     while still preserving live GBNF grammar state!
    CHECK(common_sampler_rollback_history_size(smpl_spec) > 0, "src has populated rollback ring");
    common_sampler * smpl_dst = common_sampler_init(model, sp);
    common_sampler_copy(smpl_spec, smpl_dst);
    CHECK(common_sampler_rollback_history_size(smpl_dst) == 0,
          "common_sampler_copy does NOT deep-clone historical snapshots (history size == 0)");
    CHECK(get_mask(smpl_dst) == mask_ref,
          "common_sampler_copy preserves exact live GBNF grammar state");

    common_sampler_free(smpl_dst);
    common_sampler_free(smpl_spec);
    common_sampler_free(smpl_ref);
    llama_model_free(model);
}

int main() {
    test_jump_forward_and_batch_equivalence();
    test_speculative_rollback_exact_mask();
    test_jump_forward_env_escape_hatch();
    test_common_sampler_gbnf_rollback_ring_and_gating();

    std::printf("\n=== test-llguidance-jump: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
