#include "sampling.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

extern bool     common_llg_last_init_cache_hit();
extern uint64_t common_llg_cache_hits();
extern uint64_t common_llg_cache_misses();
extern void     common_llg_cache_clear();
extern bool     common_llg_can_compile(const llama_vocab * vocab, const char * grammar_kind,
                                       const char * grammar_data, bool * out_cache_hit);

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

// 5. Strict nested JSON Schema with `"type": "array"` (exact fleet_status benchmark schema):
//    verify Jump-Forward cuts decode steps by >= 35% (>= 1.5x speedup), handles optional whitespace,
//    and preserves 100% schema validity across speculative array rollback!
static void test_array_schema_jump_forward_speedup_and_rollback() {
    std::printf("--- [5] Strict JSON schema with array: >= 35%% decode-step reduction, whitespace & array rollback ---\n");

    const std::filesystem::path vocab_path =
            std::filesystem::path(__FILE__).parent_path().parent_path() / "models" / "ggml-vocab-llama-bpe.gguf";
    CHECK(std::filesystem::exists(vocab_path), "ggml-vocab-llama-bpe.gguf exists");

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_path.string().c_str(), mparams);
    CHECK(model != nullptr, "vocab-only model loaded for array schema test");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    CHECK(vocab != nullptr, "vocab retrieved");

    // Exact benchmark schema from scripts/bench_overhaul_7track.py (with nested array of objects!)
    const std::string fleet_schema = R"({
        "type": "object",
        "properties": {
            "service_name": {"type": "string"},
            "version": {"type": "string"},
            "healthy": {"type": "boolean"},
            "nodes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "hostname": {"type": "string"},
                        "gpu_cus": {"type": "integer"},
                        "memory_gb": {"type": "integer"}
                    },
                    "required": ["hostname", "gpu_cus", "memory_gb"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["service_name", "version", "healthy", "nodes"],
        "additionalProperties": false
    })";

    const std::string target_json =
            R"({"service_name":"llama","version":"1.2.0","healthy":true,"nodes":[{"hostname":"node-001","gpu_cus":40,"memory_gb":128},{"hostname":"node-002","gpu_cus":40,"memory_gb":128},{"hostname":"node-003","gpu_cus":40,"memory_gb":128}]})";

    common_llg_cache_clear();
    const std::string llg_lark = "%llguidance {}\nstart: %json " + fleet_schema;
    bool was_cached = true;
    CHECK(common_llg_can_compile(vocab, "lark", llg_lark.c_str(), &was_cached),
          "array JSON schema compiles via llguidance");
    CHECK(!was_cached, "first compile is a cache miss");

    llama_sampler * smpl = llama_sampler_init_llg(vocab, "lark", llg_lark.c_str());
    CHECK(smpl != nullptr, "llg sampler initialized for array JSON schema");
    CHECK(common_llg_last_init_cache_hit(), "subsequent init hits compiled grammar cache");

    // Simulate decode loop with Jump-Forward: whenever FF tokens match the target stream prefix,
    // they are batch-injected in 0 additional decode steps!
    std::string emitted;
    int32_t decode_steps = 0;
    int32_t total_tokens = 0;
    int32_t ff_tokens    = 0;
    int32_t ff_jumps     = 0;

    while (emitted.size() < target_json.size()) {
        // First try Jump-Forward forced tokens
        const auto ff = llama_sampler_llg_compute_ff_tokens(smpl, 64);
        if (!ff.empty()) {
            std::string ff_str;
            for (llama_token t : ff) {
                ff_str += common_token_to_piece(vocab, t, false);
            }
            CHECK(target_json.compare(emitted.size(), ff_str.size(), ff_str) == 0,
                  "every Jump-Forward span matches exact canonical target JSON");
            for (llama_token t : ff) {
                llama_sampler_accept(smpl, t);
            }
            emitted      += ff_str;
            total_tokens += static_cast<int32_t>(ff.size());
            ff_tokens    += static_cast<int32_t>(ff.size());
            ++ff_jumps;
            continue;
        }

        // Non-deterministic value byte/token: simulate model emitting 1 next token
        const std::string rem = target_json.substr(emitted.size());
        const auto rem_toks   = common_tokenize(vocab, rem, false, false);
        CHECK(!rem_toks.empty(), "remaining JSON tokenizes non-empty");

        llama_token chosen = LLAMA_TOKEN_NULL;
        // Prefer canonical next token if accepted by grammar, else single-char piece
        llama_token_data td0 = { rem_toks[0], 0.0f, 0.0f };
        llama_token_data_array arr0 = { &td0, 1, -1, false };
        llama_sampler_apply(smpl, &arr0);
        if (std::isfinite(td0.logit) && td0.logit > -1e20f) {
            chosen = rem_toks[0];
        } else {
            const auto ch_toks = common_tokenize(vocab, rem.substr(0, 1), false, false);
            CHECK(!ch_toks.empty(), "single-char fallback tokenizes");
            chosen = ch_toks[0];
            llama_token_data tdc = { chosen, 0.0f, 0.0f };
            llama_token_data_array arrc = { &tdc, 1, -1, false };
            llama_sampler_apply(smpl, &arrc);
            CHECK(std::isfinite(tdc.logit) && tdc.logit > -1e20f, "next JSON token allowed by grammar");
        }

        llama_sampler_accept(smpl, chosen);
        emitted += common_token_to_piece(vocab, chosen, false);
        ++total_tokens;
        ++decode_steps;
    }

    // Verify EOS is allowed at completion
    llama_token eos = llama_vocab_eot(vocab);
    if (eos == LLAMA_TOKEN_NULL) {
        eos = llama_vocab_eos(vocab);
    }
    llama_token_data td_eos = { eos, 0.0f, 0.0f };
    llama_token_data_array arr_eos = { &td_eos, 1, -1, false };
    llama_sampler_apply(smpl, &arr_eos);
    CHECK(std::isfinite(td_eos.logit) && td_eos.logit > -1e20f, "EOS allowed after valid array JSON completion");

    const double step_reduction = 1.0 - (static_cast<double>(decode_steps) / static_cast<double>(total_tokens));
    const double speedup        = static_cast<double>(total_tokens) / static_cast<double>(std::max(1, decode_steps));
    std::printf("  Fleet JSON: %d total tokens, %d decode steps, %d FF tokens in %d jumps "
                "(%.1f%% step reduction, %.2fx speedup)\n",
                total_tokens, decode_steps, ff_tokens, ff_jumps, step_reduction * 100.0, speedup);

    CHECK(emitted == target_json, "emitted JSON matches target bit-for-bit");
    CHECK(step_reduction >= 0.35, "Jump-Forward cuts decode steps by >= 35% (>= 1.5x speedup) on array schema");
    CHECK(speedup >= 1.5, "Jump-Forward achieves >= 1.5x decode speedup on strict array JSON schema");
    CHECK(ff_jumps >= 8, "Jump-Forward fires repeatedly across root and array object keys");

    // Verify speculative rollback across array element boundary (e.g. `,{"hostname":"` -> rollback -> `]}`)
    llama_sampler * smpl_rb = llama_sampler_init_llg(vocab, "lark", llg_lark.c_str());
    const std::string prefix_before_arr_choice =
            R"({"service_name":"llama","version":"1.2.0","healthy":true,"nodes":[{"hostname":"node-001","gpu_cus":40,"memory_gb":128})";
    const auto p_toks = common_tokenize(vocab, prefix_before_arr_choice, false, false);
    for (llama_token t : p_toks) {
        llama_sampler_accept(smpl_rb, t);
    }
    // Speculatively take `,{"hostname":"bad"` then roll back cleanly and close `]}`!
    const auto wrong_cont = common_tokenize(vocab, R"(,{"hostname":"bad")", false, false);
    CHECK(wrong_cont.size() >= 3, "array continuation tokenized");
    for (llama_token t : wrong_cont) {
        llama_sampler_accept(smpl_rb, t);
    }
    CHECK(llama_sampler_llg_rollback(smpl_rb, wrong_cont.size()), "rollback across array loop succeeded");
    const auto close_toks = common_tokenize(vocab, "]}", false, false);
    for (llama_token t : close_toks) {
        llama_token_data td = { t, 0.0f, 0.0f };
        llama_token_data_array arr = { &td, 1, -1, false };
        llama_sampler_apply(smpl_rb, &arr);
        CHECK(std::isfinite(td.logit) && td.logit > -1e20f, "closing `]}` valid immediately after array rollback");
        llama_sampler_accept(smpl_rb, t);
    }
    llama_token_data td_eos2 = { eos, 0.0f, 0.0f };
    llama_token_data_array arr_eos2 = { &td_eos2, 1, -1, false };
    llama_sampler_apply(smpl_rb, &arr_eos2);
    CHECK(std::isfinite(td_eos2.logit) && td_eos2.logit > -1e20f, "EOS valid after array rollback & close");

    // Verify optional pretty-printed whitespace does NOT break PDA Jump-Forward
    llama_sampler * smpl_ws = llama_sampler_init_llg(vocab, "lark", llg_lark.c_str());
    const auto ws_toks = common_tokenize(vocab, "{\n  \"service_name\": \"llama\"", false, false);
    for (llama_token t : ws_toks) {
        llama_sampler_accept(smpl_ws, t);
    }
    const auto ff_after_ws = llama_sampler_llg_compute_ff_tokens(smpl_ws, 32);
    std::string ff_ws_str;
    for (llama_token t : ff_after_ws) {
        ff_ws_str += common_token_to_piece(vocab, t, false);
    }
    CHECK(ff_ws_str == ",\"version\":\"", "optional JSON whitespace tolerated and Jump-Forward still fires");

    llama_sampler_free(smpl_ws);
    llama_sampler_free(smpl_rb);
    llama_sampler_free(smpl);
    llama_model_free(model);
}

// 6. Grammar LRU cache eliminates repeated compile + vocab-index cost (< 1 ms per cached request)
static void test_grammar_lru_cache_speedup() {
    std::printf("--- [6] Grammar LRU cache hit eliminates repeated compile cost (< 1 ms) ---\n");

    const std::filesystem::path vocab_path =
            std::filesystem::path(__FILE__).parent_path().parent_path() / "models" / "ggml-vocab-llama-bpe.gguf";
    CHECK(std::filesystem::exists(vocab_path), "ggml-vocab-llama-bpe.gguf exists");

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_path.string().c_str(), mparams);
    CHECK(model != nullptr, "vocab-only model loaded for cache test");
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const std::string schema = R"({
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "status": {"enum": ["ok", "degraded", "down"]},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "note": {"type": ["string", "null"]}
        },
        "required": ["id", "status", "tags", "note"],
        "additionalProperties": false
    })";

    common_llg_cache_clear();
    const auto t0 = std::chrono::steady_clock::now();
    llama_sampler * s0 = llama_sampler_init_llg(vocab, "json_schema", schema.c_str());
    const auto t1 = std::chrono::steady_clock::now();
    const double cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CHECK(s0 != nullptr, "cold llg init succeeded");
    CHECK(!common_llg_last_init_cache_hit(), "cold init recorded cache miss");
    CHECK(common_llg_cache_misses() == 1, "cache_misses == 1 after cold init");
    llama_sampler_free(s0);

    constexpr int kWarmIters = 20;
    const auto tw0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kWarmIters; ++i) {
        llama_sampler * sw = llama_sampler_init_llg(vocab, "json_schema", schema.c_str());
        CHECK(sw != nullptr, "cached llg init succeeded");
        CHECK(common_llg_last_init_cache_hit(), "warm init hit grammar cache");
        llama_sampler_free(sw);
    }
    const auto tw1 = std::chrono::steady_clock::now();
    const double avg_warm_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count() / kWarmIters;
    std::printf("  Grammar cache: cold=%.3f ms, warm_avg=%.4f ms (hits=%llu, misses=%llu)\n",
                cold_ms, avg_warm_ms,
                static_cast<unsigned long long>(common_llg_cache_hits()),
                static_cast<unsigned long long>(common_llg_cache_misses()));

    CHECK(common_llg_cache_hits() == kWarmIters, "all warm requests hit grammar LRU cache");
    CHECK(avg_warm_ms < 1.0, "cached grammar setup overhead must be < 1.0 ms");

    llama_model_free(model);
}

// 7. Clean JSON termination: after root '}' / ']' / scalar completes, disallow trailing '\t' / ' ' / '\n'
//    whitespace padding and transition immediately to EOG-only acceptance!
static void test_clean_json_termination_no_trailing_whitespace() {
    std::printf("--- [7] Clean JSON termination: EOG-only after closing '}' (no trailing '\\t' padding) ---\n");

    llama_token eos = 0;
    auto vocab = build_test_vocab(eos);
    // Add explicit whitespace & brace+whitespace tokens that models (e.g. Qwen4) otherwise pad with
    const llama_token tok_tab      = static_cast<llama_token>(vocab.size()); vocab.push_back("\t");
    const llama_token tok_tab2     = static_cast<llama_token>(vocab.size()); vocab.push_back("\t\t");
    const llama_token tok_nl       = static_cast<llama_token>(vocab.size()); vocab.push_back("\n");
    const llama_token tok_cr       = static_cast<llama_token>(vocab.size()); vocab.push_back("\r");
    const llama_token tok_sp2      = static_cast<llama_token>(vocab.size()); vocab.push_back("  ");
    const llama_token tok_brace_tb = static_cast<llama_token>(vocab.size()); vocab.push_back("}\t");
    const llama_token tok_brace_nl = static_cast<llama_token>(vocab.size()); vocab.push_back("}\n");
    const llama_token tok_brace_sp = static_cast<llama_token>(vocab.size()); vocab.push_back("} ");
    const llama_token tok_space    = find_tok(vocab, " ");

    const std::string obj_schema = R"({
        "type": "object",
        "properties": {
            "ok": { "type": "boolean" }
        },
        "required": ["ok"],
        "additionalProperties": false
    })";

    llama_sampler * smpl = llama_sampler_init_llg_from_pieces(vocab, eos, "json_schema", obj_schema.c_str());
    CHECK(smpl != nullptr, "llg sampler initialized for clean EOS test");

    // Advance to just before closing '}' (`{"ok":true`)
    const auto hdr = llama_sampler_llg_compute_ff_tokens(smpl, 32);
    CHECK(detok(vocab, hdr) == "{\"ok\":", "header matches");
    for (llama_token t : hdr) {
        llama_sampler_accept(smpl, t);
    }
    llama_sampler_accept(smpl, find_tok(vocab, "true"));

    // Right before '}': exact '}' must be allowed, while '}\t', '}\n', '} ' must be masked out!
    const auto pre_close = compute_allowed_mask(smpl, vocab.size());
    CHECK(pre_close[static_cast<size_t>(find_tok(vocab, "}"))], "exact closing '}' allowed");
    CHECK(!pre_close[static_cast<size_t>(tok_brace_tb)], "combined '}\\t' token disallowed");
    CHECK(!pre_close[static_cast<size_t>(tok_brace_nl)], "combined '}\\n' token disallowed");
    CHECK(!pre_close[static_cast<size_t>(tok_brace_sp)], "combined '} ' token disallowed");

    // Accept closing '}' -> state must transition directly to EOG-only!
    llama_sampler_accept(smpl, find_tok(vocab, "}"));
    const auto post_close = compute_allowed_mask(smpl, vocab.size());
    CHECK(post_close[static_cast<size_t>(eos)], "EOS allowed immediately after root '}'");
    CHECK(!post_close[static_cast<size_t>(tok_tab)],   "trailing '\\t' strictly disallowed after root '}'");
    CHECK(!post_close[static_cast<size_t>(tok_tab2)],  "trailing '\\t\\t' strictly disallowed after root '}'");
    CHECK(!post_close[static_cast<size_t>(tok_nl)],    "trailing '\\n' strictly disallowed after root '}'");
    CHECK(!post_close[static_cast<size_t>(tok_cr)],    "trailing '\\r' strictly disallowed after root '}'");
    CHECK(!post_close[static_cast<size_t>(tok_space)], "trailing ' ' strictly disallowed after root '}'");
    CHECK(!post_close[static_cast<size_t>(tok_sp2)],   "trailing '  ' strictly disallowed after root '}'");

    // Count total allowed tokens after '}': MUST be strictly 1 (EOG only)!
    int n_allowed = 0;
    for (bool b : post_close) {
        if (b) ++n_allowed;
    }
    CHECK(n_allowed == 1, "strictly EOG-only (1 token allowed) after root JSON object completes");
    llama_sampler_free(smpl);

    // Also verify on real BPE vocab with fleet_status schema
    const std::filesystem::path vocab_path =
            std::filesystem::path(__FILE__).parent_path().parent_path() / "models" / "ggml-vocab-llama-bpe.gguf";
    if (std::filesystem::exists(vocab_path)) {
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        llama_model * model = llama_model_load_from_file(vocab_path.string().c_str(), mparams);
        CHECK(model != nullptr, "vocab-only model loaded for real-vocab clean EOS test");
        const llama_vocab * rvocab = llama_model_get_vocab(model);
        llama_sampler * rsmpl = llama_sampler_init_llg(rvocab, "json_schema", obj_schema.c_str());
        CHECK(rsmpl != nullptr, "real-vocab llg sampler created");

        const auto toks = common_tokenize(rvocab, "{\"ok\":true}", false, false);
        for (llama_token t : toks) {
            llama_sampler_accept(rsmpl, t);
        }

        // Check every whitespace piece is masked out and EOG is allowed
        for (const char * ws : { "\t", " ", "\n", "\r\n", "\t\t" }) {
            const auto wt = common_tokenize(rvocab, ws, false, false);
            for (llama_token t : wt) {
                llama_token_data td = { t, 0.0f, 0.0f };
                llama_token_data_array arr = { &td, 1, -1, false };
                llama_sampler_apply(rsmpl, &arr);
                CHECK(!std::isfinite(td.logit) || td.logit <= -1e20f,
                      "real BPE whitespace token masked out after closing '}'");
            }
        }
        llama_token reos = llama_vocab_eot(rvocab);
        if (reos == LLAMA_TOKEN_NULL) reos = llama_vocab_eos(rvocab);
        llama_token_data td_e = { reos, 0.0f, 0.0f };
        llama_token_data_array arr_e = { &td_e, 1, -1, false };
        llama_sampler_apply(rsmpl, &arr_e);
        CHECK(std::isfinite(td_e.logit) && td_e.logit > -1e20f,
              "real BPE EOG token allowed immediately after closing '}'");

        llama_sampler_free(rsmpl);
        llama_model_free(model);
    }
}

int main() {
    test_jump_forward_and_batch_equivalence();
    test_speculative_rollback_exact_mask();
    test_jump_forward_env_escape_hatch();
    test_common_sampler_gbnf_rollback_ring_and_gating();
    test_array_schema_jump_forward_speedup_and_rollback();
    test_grammar_lru_cache_speedup();
    test_clean_json_termination_no_trailing_whitespace();

    std::printf("\n=== test-llguidance-jump: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
