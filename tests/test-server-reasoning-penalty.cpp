// Unit tests for:
//   1. Training-free <think> overthinking-marker logit penalty sampler (--think-branch-penalty)
//   2. Per-request reasoning_effort / chat_template_kwargs / think_branch_penalty handling
//      across OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages endpoints.
//
// Run from repo root:
//   build/bin/test-server-reasoning-penalty

#include "server-common.h"
#include "server-task.h"

#include "arg.h"
#include "chat.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "sampling.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond << std::endl;  \
            throw std::runtime_error("test failed");                                            \
        }                                                                                       \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                                   \
    do {                                                                                        \
        const float _a = (a);                                                                   \
        const float _b = (b);                                                                   \
        if (std::fabs(_a - _b) > (eps)) {                                                       \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK_NEAR failed: "                 \
                      << _a << " vs " << _b << " (tol " << (eps) << ")" << std::endl;           \
            throw std::runtime_error("test failed");                                            \
        }                                                                                       \
    } while (0)

static std::string find_repo_file(const std::string & rel_path) {
    for (const std::string & prefix : { std::string(""), std::string("../"), std::string("../../") }) {
        std::ifstream fs(prefix + rel_path, std::ios_base::binary);
        if (fs.is_open()) {
            return prefix + rel_path;
        }
    }
    throw std::runtime_error("cannot locate repo file: " + rel_path);
}

static std::string read_repo_file(const std::string & rel_path) {
    const std::string path = find_repo_file(rel_path);
    std::ifstream fs(path, std::ios_base::binary);
    if (!fs.is_open()) {
        throw std::runtime_error("cannot open: " + path);
    }
    return std::string((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
}

static std::vector<llama_token_data> make_candidates(size_t n_vocab, float init_logit = 5.0f) {
    std::vector<llama_token_data> cur;
    cur.reserve(n_vocab);
    for (size_t i = 0; i < n_vocab; ++i) {
        cur.push_back(llama_token_data{ (llama_token) i, init_logit, 0.0f });
    }
    return cur;
}

static void test_think_branch_penalty_state_machine() {
    const std::vector<std::string> pieces = {
        /*  0 */ "<think>",
        /*  1 */ "</think>",
        /*  2 */ "Wait",
        /*  3 */ " Wait",
        /*  4 */ "\nWait",
        /*  5 */ "Wait,",
        /*  6 */ "But",
        /*  7 */ " However",
        /*  8 */ "Alternatively",
        /*  9 */ "Hold",
        /* 10 */ " Actually",
        /* 11 */ "Waiting",
        /* 12 */ "Butter",
        /* 13 */ "hello",
        /* 14 */ "Let",
        /* 15 */ " me",
        /* 16 */ " double",
        /* 17 */ " check",
        /* 18 */ "On",
        /* 19 */ " the",
        /* 20 */ " other",
        /* 21 */ " hand",
        /* 22 */ "<",
        /* 23 */ "think",
        /* 24 */ ">",
        /* 25 */ "</",
    };

    const float penalty = 2.5f;
    llama_sampler * smpl = llama_sampler_init_think_branch_penalty_from_pieces(pieces, penalty);
    CHECK(smpl != nullptr);
    CHECK(std::string(llama_sampler_name(smpl)) == "think-branch-penalty");
    CHECK(!llama_sampler_think_branch_penalty_get_in_think(smpl));

    // 1. Outside <think>: all logits untouched
    {
        auto cur = make_candidates(pieces.size(), 5.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, true };
        llama_sampler_apply(smpl, &cur_p);
        for (size_t i = 0; i < cur.size(); ++i) {
            CHECK_NEAR(cur[i].logit, 5.0f, 1e-6f);
        }
        CHECK(cur_p.sorted);
    }

    // 2. Accept single-token <think>: branch-marker tokens penalized by exact `penalty`, non-markers untouched
    llama_sampler_accept(smpl, 0);
    CHECK(llama_sampler_think_branch_penalty_get_in_think(smpl));
    {
        auto cur = make_candidates(pieces.size(), 5.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, true };
        llama_sampler_apply(smpl, &cur_p);
        CHECK(!cur_p.sorted);

        for (llama_token tok = 2; tok <= 10; ++tok) {
            CHECK_NEAR(cur[tok].logit, 5.0f - penalty, 1e-5f);
        }
        for (llama_token tok : { 0, 1, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 }) {
            CHECK_NEAR(cur[tok].logit, 5.0f, 1e-6f);
        }
    }

    // 3. Reordered / subset candidate array (fallback search path)
    {
        std::vector<llama_token_data> cur = {
            { 13, 8.0f, 0.0f }, // "hello"
            {  3, 7.0f, 0.0f }, // " Wait"
            { 11, 6.0f, 0.0f }, // "Waiting"
            {  7, 5.0f, 0.0f }, // " However"
        };
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, true };
        llama_sampler_apply(smpl, &cur_p);
        CHECK(!cur_p.sorted);
        CHECK_NEAR(cur[0].logit, 8.0f, 1e-6f);
        CHECK_NEAR(cur[1].logit, 7.0f - penalty, 1e-5f);
        CHECK_NEAR(cur[2].logit, 6.0f, 1e-6f);
        CHECK_NEAR(cur[3].logit, 5.0f - penalty, 1e-5f);
    }

    // 4. Multi-token phrase tracking: "Let" + " me" -> penalizes " double" (16) and " check" (17)
    llama_sampler_accept(smpl, 14); // "Let"
    llama_sampler_accept(smpl, 15); // " me"
    {
        auto cur = make_candidates(pieces.size(), 5.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smpl, &cur_p);
        CHECK_NEAR(cur[16].logit, 5.0f - penalty, 1e-5f); // " double"
        CHECK_NEAR(cur[17].logit, 5.0f - penalty, 1e-5f); // " check"
        CHECK_NEAR(cur[2].logit,  5.0f - penalty, 1e-5f); // "Wait" (penalized once)
        CHECK_NEAR(cur[13].logit, 5.0f,           1e-6f); // "hello" untouched
        CHECK_NEAR(cur[20].logit, 5.0f,           1e-6f); // " other" untouched
    }

    // 5. Multi-token phrase tracking: "On" + " the" -> penalizes " other" (20), then " hand" (21)
    llama_sampler_accept(smpl, 16); // " double" (separates previous word from "On")
    llama_sampler_accept(smpl, 17); // " check"
    llama_sampler_accept(smpl, 5);  // "Wait," (ends with comma punctuation, non-alnum boundary before "On")
    llama_sampler_accept(smpl, 18); // "On"
    llama_sampler_accept(smpl, 19); // " the"
    {
        auto cur = make_candidates(pieces.size(), 5.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smpl, &cur_p);
        CHECK_NEAR(cur[20].logit, 5.0f - penalty, 1e-5f); // " other"
        CHECK_NEAR(cur[21].logit, 5.0f,           1e-6f); // " hand" not yet
    }
    llama_sampler_accept(smpl, 20); // " other"
    {
        auto cur = make_candidates(pieces.size(), 5.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smpl, &cur_p);
        CHECK_NEAR(cur[21].logit, 5.0f - penalty, 1e-5f); // " hand"
    }

    // 6. Clone preserves in_think state and decouples instances
    llama_sampler * cloned = llama_sampler_clone(smpl);
    CHECK(cloned != nullptr);
    CHECK(llama_sampler_think_branch_penalty_get_in_think(cloned));

    // Closing </think> on original does not affect clone
    llama_sampler_accept(smpl, 1);
    CHECK(!llama_sampler_think_branch_penalty_get_in_think(smpl));
    CHECK(llama_sampler_think_branch_penalty_get_in_think(cloned));

    // Outside </think> on original: logits 100% untouched again
    {
        auto cur = make_candidates(pieces.size(), 5.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smpl, &cur_p);
        for (size_t i = 0; i < cur.size(); ++i) {
            CHECK_NEAR(cur[i].logit, 5.0f, 1e-6f);
        }
    }

    // Clone still penalizes until reset()
    {
        auto cur = make_candidates(pieces.size(), 5.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(cloned, &cur_p);
        CHECK_NEAR(cur[2].logit, 5.0f - penalty, 1e-5f);
        CHECK_NEAR(cur[21].logit, 5.0f - penalty, 1e-5f);
    }
    llama_sampler_reset(cloned);
    CHECK(!llama_sampler_think_branch_penalty_get_in_think(cloned));
    {
        auto cur = make_candidates(pieces.size(), 5.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(cloned, &cur_p);
        for (size_t i = 0; i < cur.size(); ++i) {
            CHECK_NEAR(cur[i].logit, 5.0f, 1e-6f);
        }
    }
    llama_sampler_free(cloned);

    // 7. Multi-token <think> and </think> fallback: "<" + "think" + ">" and "</" + "think" + ">"
    llama_sampler_accept(smpl, 22); // "<"
    llama_sampler_accept(smpl, 23); // "think"
    CHECK(!llama_sampler_think_branch_penalty_get_in_think(smpl));
    llama_sampler_accept(smpl, 24); // ">"
    CHECK(llama_sampler_think_branch_penalty_get_in_think(smpl));
    {
        auto cur = make_candidates(pieces.size(), 4.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smpl, &cur_p);
        CHECK_NEAR(cur[2].logit, 4.0f - penalty, 1e-5f);
    }
    llama_sampler_accept(smpl, 25); // "</"
    llama_sampler_accept(smpl, 23); // "think"
    llama_sampler_accept(smpl, 24); // ">"
    CHECK(!llama_sampler_think_branch_penalty_get_in_think(smpl));

    // 8. Forced-open thinking via set_in_think(true)
    llama_sampler_think_branch_penalty_set_in_think(smpl, true);
    CHECK(llama_sampler_think_branch_penalty_get_in_think(smpl));
    {
        auto cur = make_candidates(pieces.size(), 3.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smpl, &cur_p);
        CHECK_NEAR(cur[6].logit, 3.0f - penalty, 1e-5f);
        CHECK_NEAR(cur[13].logit, 3.0f, 1e-6f);
    }
    llama_sampler_free(smpl);

    // 9. Custom markers list and zero-penalty no-op
    {
        const std::vector<std::string> custom_pieces = { "<think>", " Hmm,", "Wait", "world" };
        llama_sampler * custom = llama_sampler_init_think_branch_penalty_from_pieces(
                custom_pieces, 1.5f, { "Hmm" });
        llama_sampler_accept(custom, 0);
        auto cur = make_candidates(custom_pieces.size(), 2.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(custom, &cur_p);
        CHECK_NEAR(cur[1].logit, 0.5f, 1e-5f); // " Hmm," matched custom marker "Hmm"
        CHECK_NEAR(cur[2].logit, 2.0f, 1e-6f); // "Wait" not in custom list
        CHECK_NEAR(cur[3].logit, 2.0f, 1e-6f);
        llama_sampler_free(custom);

        llama_sampler * noop = llama_sampler_init_think_branch_penalty_from_pieces(pieces, 0.0f);
        llama_sampler_think_branch_penalty_set_in_think(noop, true);
        auto cur2 = make_candidates(pieces.size(), 2.0f);
        llama_token_data_array cur_p2 = { cur2.data(), cur2.size(), -1, false };
        llama_sampler_apply(noop, &cur_p2);
        CHECK_NEAR(cur2[2].logit, 2.0f, 1e-6f);
        llama_sampler_free(noop);
    }

    std::cout << "[test-server-reasoning-penalty] think-branch-penalty state machine passed!" << std::endl;
}

static void test_real_vocab_and_cli_arg() {
    // CLI flag parsing: --think-branch-penalty
    {
        common_params params;
        CHECK_NEAR(params.sampling.think_branch_penalty, 0.0f, 1e-6f);
        const char * argv[] = { "llama-server", "--think-branch-penalty", "1.75" };
        CHECK(common_params_parse(3, const_cast<char **>(argv), params, LLAMA_EXAMPLE_SERVER));
        CHECK_NEAR(params.sampling.think_branch_penalty, 1.75f, 1e-5f);
    }

    // Real vocab GGUF: vocab_only load + llama_sampler_init_think_branch_penalty + common_sampler_init
    llama_backend_init();
    const std::string vocab_path = find_repo_file("models/ggml-vocab-qwen2.gguf");
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_path.c_str(), mparams);
    CHECK(model != nullptr);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    CHECK(vocab != nullptr);

    const auto tok_wait    = common_tokenize(vocab, " Wait",    false, false);
    const auto tok_however = common_tokenize(vocab, " However", false, false);
    const auto tok_hello   = common_tokenize(vocab, " hello",   false, false);
    CHECK(tok_wait.size() == 1);
    CHECK(tok_however.size() == 1);
    CHECK(tok_hello.size() == 1);

    // Direct sampler on real vocab
    {
        llama_sampler * smpl = llama_sampler_init_think_branch_penalty(vocab, 2.0f);
        CHECK(smpl != nullptr);

        std::vector<llama_token_data> cur = {
            { tok_wait[0],    4.0f, 0.0f },
            { tok_however[0], 4.0f, 0.0f },
            { tok_hello[0],   4.0f, 0.0f },
        };
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };

        // Outside <think>
        llama_sampler_apply(smpl, &cur_p);
        CHECK_NEAR(cur[0].logit, 4.0f, 1e-6f);
        CHECK_NEAR(cur[1].logit, 4.0f, 1e-6f);
        CHECK_NEAR(cur[2].logit, 4.0f, 1e-6f);

        // Inside <think> via forced open
        llama_sampler_think_branch_penalty_set_in_think(smpl, true);
        llama_sampler_apply(smpl, &cur_p);
        CHECK_NEAR(cur[0].logit, 2.0f, 1e-5f);
        CHECK_NEAR(cur[1].logit, 2.0f, 1e-5f);
        CHECK_NEAR(cur[2].logit, 4.0f, 1e-6f);

        llama_sampler_free(smpl);
    }

    // common_sampler_init + common_sampler_set_in_think + chain print
    {
        common_params_sampling sparams;
        sparams.think_branch_penalty = 2.0f;
        sparams.samplers = {}; // only logit_bias / think_branch_penalty + dist
        common_sampler * gsmpl = common_sampler_init(model, sparams);
        CHECK(gsmpl != nullptr);
        CHECK(common_sampler_print(gsmpl).find("think-branch-penalty") != std::string::npos);

        common_sampler_set_in_think(gsmpl, true);
        CHECK(llama_sampler_think_branch_penalty_get_in_think(
                llama_sampler_chain_get(common_sampler_get(gsmpl), 0)));
        common_sampler * cloned = common_sampler_clone(gsmpl);
        CHECK(cloned != nullptr);
        CHECK(common_sampler_print(cloned).find("think-branch-penalty") != std::string::npos);
        CHECK(llama_sampler_think_branch_penalty_get_in_think(
                llama_sampler_chain_get(common_sampler_get(cloned), 0)));
        common_sampler_reset(cloned);
        CHECK(!llama_sampler_think_branch_penalty_get_in_think(
                llama_sampler_chain_get(common_sampler_get(cloned), 0)));

        common_sampler_free(cloned);
        common_sampler_free(gsmpl);
    }

    // server_task::params_from_json_cmpl wiring for think_branch_penalty
    {
        common_params base;
        base.sampling.think_branch_penalty = 1.25f;

        // Default inherited from CLI base
        task_params tp_default = server_task::params_from_json_cmpl(vocab, base, 4096, json::object());
        CHECK_NEAR(tp_default.sampling.think_branch_penalty, 1.25f, 1e-5f);
        CHECK_NEAR(tp_default.to_json(false).at("think_branch_penalty").get<float>(), 1.25f, 1e-5f);
        CHECK_NEAR(tp_default.to_json(true).at("think_branch_penalty").get<float>(), 1.25f, 1e-5f);

        // Per-request override (including disabling with 0.0)
        task_params tp_override = server_task::params_from_json_cmpl(
                vocab, base, 4096,
                json{{"think_branch_penalty", 2.75}, {"think_branch_markers", json::array({"Wait", "Hold on"})}});
        CHECK_NEAR(tp_override.sampling.think_branch_penalty, 2.75f, 1e-5f);
        CHECK(tp_override.sampling.think_branch_markers.size() == 2);

        task_params tp_zero = server_task::params_from_json_cmpl(vocab, base, 4096, json{{"think_branch_penalty", 0.0}});
        CHECK_NEAR(tp_zero.sampling.think_branch_penalty, 0.0f, 1e-6f);

        // Negative penalty rejected
        bool threw = false;
        try {
            server_task::params_from_json_cmpl(vocab, base, 4096, json{{"think_branch_penalty", -0.5}});
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw);
    }

    llama_model_free(model);
    llama_backend_free();
    std::cout << "[test-server-reasoning-penalty] real vocab + CLI arg + server_task tests passed!" << std::endl;
}

static server_chat_params make_chat_params(const std::string & tmpl_src, bool enable_thinking, const std::string & arch = "") {
    server_chat_params p {
        /* use_jinja            */ true,
        /* prefill_assistant    */ true,
        /* reasoning_format     */ COMMON_REASONING_FORMAT_DEEPSEEK,
        /* chat_template_kwargs */ {},
        /* tmpls                */ common_chat_templates_ptr(common_chat_templates_init(nullptr, tmpl_src, "", "")),
        /* allow_image          */ false,
        /* allow_audio          */ false,
        /* enable_thinking      */ enable_thinking,
        /* media_path           */ "",
    };
    if (!arch.empty()) {
        server_arch_chat_policy(arch, p);
    }
    return p;
}

static void test_reasoning_effort_endpoints() {
    const std::string qwen4_tmpl = read_repo_file("models/templates/Qwen-Qwen4-35B-A3B.jinja");
    const std::string dsv4_tmpl  = read_repo_file("models/templates/deepseek-ai-DeepSeek-V4-Flash.jinja");

    // 1. Qwen4: startup enable_thinking=false (including startup kwarg) + per-request reasoning_effort
    {
        auto opt = make_chat_params(qwen4_tmpl, /*enable_thinking=*/ false);
        opt.chat_template_kwargs["enable_thinking"] = "false";

        // 1a. Top-level reasoning_effort: "low" -> overrides startup enable_thinking=false without conflict!
        {
            std::vector<raw_buffer> files;
            json body = json::parse(R"({
                "model": "qwen4",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "low",
                "think_branch_penalty": 2.0
            })");
            const json out = oaicompat_chat_params_parse(body, opt, files);
            const std::string prompt = out.at("prompt");
            CHECK(prompt.find("Reasoning effort is set to low.") != std::string::npos);
            CHECK(out.at("thinking_forced_open").get<bool>());
            CHECK_NEAR(out.at("think_branch_penalty").get<float>(), 2.0f, 1e-5f);
        }

        // 1b. OpenAI reasoning object: {"reasoning": {"effort": "xhigh"}}
        {
            std::vector<raw_buffer> files;
            json body = json::parse(R"({
                "model": "qwen4",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning": {"effort": "xhigh"}
            })");
            const json out = oaicompat_chat_params_parse(body, opt, files);
            const std::string prompt = out.at("prompt");
            CHECK(prompt.find("Reasoning effort is set to xhigh.") != std::string::npos);
            CHECK(out.at("thinking_forced_open").get<bool>());
        }

        // 1c. chat_template_kwargs.reasoning_effort: "low" -> overrides startup enable_thinking=false without conflict!
        {
            std::vector<raw_buffer> files;
            json body = json::parse(R"({
                "model": "qwen4",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"reasoning_effort": "low"}
            })");
            const json out = oaicompat_chat_params_parse(body, opt, files);
            const std::string prompt = out.at("prompt");
            CHECK(prompt.find("Reasoning effort is set to low.") != std::string::npos);
            CHECK(out.at("thinking_forced_open").get<bool>());
        }

        // 1d. Validation: empty or non-string reasoning_effort throws std::invalid_argument
        for (const char * bad : {
                R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":""})",
                R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":123})",
                R"({"messages":[{"role":"user","content":"hi"}],"reasoning":{"effort":""}})" }) {
            std::vector<raw_buffer> files;
            json body = json::parse(bad);
            bool threw = false;
            try {
                oaicompat_chat_params_parse(body, opt, files);
            } catch (const std::invalid_argument &) {
                threw = true;
            }
            CHECK(threw);
        }
    }

    // 2. Qwen4: startup enable_thinking=true + per-request reasoning_effort="off" + precedence + explicit conflict
    {
        auto opt = make_chat_params(qwen4_tmpl, /*enable_thinking=*/ true);
        opt.chat_template_kwargs["enable_thinking"] = "true";

        // 2a. reasoning_effort: "off" overrides startup enable_thinking=true without conflict
        {
            std::vector<raw_buffer> files;
            json body = json::parse(R"({
                "model": "qwen4",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "off"
            })");
            const json out = oaicompat_chat_params_parse(body, opt, files);
            const std::string prompt = out.at("prompt");
            CHECK(prompt.find("Reasoning effort is set to off.") != std::string::npos);
            CHECK(!out.at("thinking_forced_open").get<bool>());
        }

        // 2b. Precedence: chat_template_kwargs.reasoning_effort wins over top-level reasoning_effort
        {
            std::vector<raw_buffer> files;
            json body = json::parse(R"({
                "model": "qwen4",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "off",
                "chat_template_kwargs": {"reasoning_effort": "low"}
            })");
            const json out = oaicompat_chat_params_parse(body, opt, files);
            const std::string prompt = out.at("prompt");
            CHECK(prompt.find("Reasoning effort is set to low.") != std::string::npos);
            CHECK(out.at("thinking_forced_open").get<bool>());
        }

        // 2c. Explicit user conflict in chat_template_kwargs is still caught by template
        {
            std::vector<raw_buffer> files;
            json body = json::parse(R"({
                "model": "qwen4",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "off"}
            })");
            bool threw = false;
            try {
                oaicompat_chat_params_parse(body, opt, files);
            } catch (const std::exception & e) {
                threw = std::string(e.what()).find("Conflicting") != std::string::npos;
            }
            CHECK(threw);
        }
    }

    // 3. DeepSeek-V4 template with reasoning_effort="max" + chat_template_kwargs.enable_thinking=true
    {
        auto opt = make_chat_params(dsv4_tmpl, /*enable_thinking=*/ false, "deepseek4");
        std::vector<raw_buffer> files;
        json body = json::parse(R"({
            "model": "dsv4",
            "messages": [{"role": "user", "content": "solve x^2=4"}],
            "reasoning_effort": "max",
            "chat_template_kwargs": {"enable_thinking": true}
        })");
        const json out = oaicompat_chat_params_parse(body, opt, files);
        const std::string prompt = out.at("prompt");
        CHECK(prompt.find("Reasoning Effort: Beyond maximum") != std::string::npos);
        CHECK(out.at("thinking_forced_open").get<bool>());
    }

    // 4. OpenAI Responses API: convert_responses_to_chatcmpl -> oaicompat_chat_params_parse
    {
        auto opt = make_chat_params(qwen4_tmpl, /*enable_thinking=*/ false);
        opt.chat_template_kwargs["enable_thinking"] = "false";

        json resp_req = json::parse(R"({
            "model": "qwen4",
            "input": "hello",
            "reasoning": {"effort": "low"},
            "think_branch_penalty": 2.25,
            "chat_template_kwargs": {"preserve_thinking": false}
        })");
        json chat_req = convert_responses_to_chatcmpl(resp_req);
        CHECK(chat_req.at("reasoning_effort").get<std::string>() == "low");
        CHECK(!chat_req.contains("reasoning"));
        CHECK(chat_req.contains("chat_template_kwargs"));
        CHECK(!chat_req.at("chat_template_kwargs").at("preserve_thinking").get<bool>());
        CHECK_NEAR(chat_req.at("think_branch_penalty").get<float>(), 2.25f, 1e-5f);

        std::vector<raw_buffer> files;
        const json out = oaicompat_chat_params_parse(chat_req, opt, files);
        CHECK(out.at("prompt").get<std::string>().find("Reasoning effort is set to low.") != std::string::npos);
        CHECK(out.at("thinking_forced_open").get<bool>());
        CHECK_NEAR(out.at("think_branch_penalty").get<float>(), 2.25f, 1e-5f);
    }

    // 5. Anthropic Messages API: convert_anthropic_to_oai -> oaicompat_chat_params_parse
    {
        auto opt = make_chat_params(qwen4_tmpl, /*enable_thinking=*/ false);

        // 5a. thinking enabled + output_config.effort="low" + think_branch_penalty
        {
            json anth_req = json::parse(R"({
                "model": "qwen4",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "enabled", "budget_tokens": 4096},
                "output_config": {"effort": "low"},
                "think_branch_penalty": 1.5
            })");
            json oai_req = convert_anthropic_to_oai(anth_req);
            CHECK(oai_req.at("thinking_budget_tokens").get<int>() == 4096);
            CHECK(oai_req.at("reasoning_effort").get<std::string>() == "low");
            CHECK(oai_req.at("chat_template_kwargs").at("enable_thinking").get<bool>());
            CHECK_NEAR(oai_req.at("think_branch_penalty").get<float>(), 1.5f, 1e-5f);

            std::vector<raw_buffer> files;
            const json out = oaicompat_chat_params_parse(oai_req, opt, files);
            CHECK(out.at("prompt").get<std::string>().find("Reasoning effort is set to low.") != std::string::npos);
            CHECK(out.at("thinking_forced_open").get<bool>());
            CHECK_NEAR(out.at("think_branch_penalty").get<float>(), 1.5f, 1e-5f);
        }

        // 5b. thinking disabled
        {
            auto opt_on = make_chat_params(qwen4_tmpl, /*enable_thinking=*/ true);
            json anth_req = json::parse(R"({
                "model": "qwen4",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"}
            })");
            json oai_req = convert_anthropic_to_oai(anth_req);
            CHECK(!oai_req.at("chat_template_kwargs").at("enable_thinking").get<bool>());

            std::vector<raw_buffer> files;
            const json out = oaicompat_chat_params_parse(oai_req, opt_on, files);
            CHECK(out.at("prompt").get<std::string>().find("Reasoning effort is set to off.") != std::string::npos);
            CHECK(!out.at("thinking_forced_open").get<bool>());
        }

        // 5c. output_config.effort without thinking + chat_template_kwargs passthrough
        {
            json anth_req = json::parse(R"({
                "model": "qwen4",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "hi"}],
                "output_config": {"effort": "xhigh"},
                "chat_template_kwargs": {"preserve_thinking": false}
            })");
            json oai_req = convert_anthropic_to_oai(anth_req);
            CHECK(oai_req.at("reasoning_effort").get<std::string>() == "xhigh");
            CHECK(!oai_req.at("chat_template_kwargs").at("preserve_thinking").get<bool>());

            std::vector<raw_buffer> files;
            const json out = oaicompat_chat_params_parse(oai_req, opt, files);
            CHECK(out.at("prompt").get<std::string>().find("Reasoning effort is set to xhigh.") != std::string::npos);
            CHECK(out.at("thinking_forced_open").get<bool>());
        }
    }

    // 6. Qwen4 unclosed-<think> parser fallback: completed reply without </think> populates content + tool_calls
    {
        common_chat_parser_params pp;
        pp.format               = COMMON_CHAT_FORMAT_QWEN4_XML;
        pp.reasoning_format     = COMMON_REASONING_FORMAT_AUTO;
        pp.thinking_forced_open = true;
        pp.parse_tool_calls     = true;

        // 6a. Normal closed </think> keeps reasoning_content and content separated
        const auto closed = common_chat_parse("reasoning here</think>Final answer.", /* is_partial = */ false, pp);
        CHECK(closed.reasoning_content == "reasoning here");
        CHECK(closed.content == "Final answer.");

        // 6b. Partial streaming inside open <think> still streams into reasoning_content
        const auto partial = common_chat_parse("still thinking...", /* is_partial = */ true, pp);
        CHECK(partial.reasoning_content == "still thinking...");
        CHECK(partial.content.empty());

        // 6c. Completed unclosed <think> (no </think>) recovers non-empty content instead of blank reply
        const auto unclosed = common_chat_parse("The answer is 42.", /* is_partial = */ false, pp);
        CHECK(unclosed.content == "The answer is 42.");

        // 6d. Completed unclosed <think> with XML tool call recovers tool call cleanly
        const auto unclosed_tool = common_chat_parse(
            "Calling tool\n<tool_call>\n<function=lookup>\n<parameter=q>\nhello\n</parameter>\n</function>\n</tool_call>",
            /* is_partial = */ false, pp);
        CHECK(unclosed_tool.tool_calls.size() == 1);
        CHECK(unclosed_tool.tool_calls[0].name == "lookup");
    }

    std::cout << "[test-server-reasoning-penalty] reasoning_effort + chat_template_kwargs + Qwen4 unclosed-think tests passed!" << std::endl;
}

static void test_reasoning_budget_sampler() {
    const std::vector<std::string> pieces = {
        "<think>", "</think>", "The", " answer", " is", " 42",
    };

    // 1. Forced-open thinking capped at 3 tokens: tokens 0..2 unaffected, token 3 forces </think> (id=1).
    {
        llama_sampler * smpl = llama_sampler_init_reasoning_budget_from_pieces(pieces, 3);
        llama_sampler_reasoning_budget_set_in_think(smpl, true);
        CHECK(llama_sampler_reasoning_budget_get_in_think(smpl));

        for (int step = 0; step < 3; ++step) {
            auto cur = make_candidates(pieces.size(), 2.0f);
            llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
            llama_sampler_apply(smpl, &cur_p);
            for (size_t i = 0; i < cur.size(); ++i) {
                CHECK_NEAR(cur[i].logit, 2.0f, 1e-6f);
            }
            llama_sampler_accept(smpl, 2);
        }

        // At budget (3 tokens accepted inside <think>), only </think> (id=1) remains finite.
        {
            auto cur = make_candidates(pieces.size(), 2.0f);
            llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
            llama_sampler_apply(smpl, &cur_p);
            CHECK(std::isfinite(cur[1].logit));
            for (size_t i = 0; i < cur.size(); ++i) {
                if (i != 1) {
                    CHECK(cur[i].logit == -INFINITY);
                }
            }
        }

        // Accepting </think> exits thinking; subsequent answer tokens are completely unrestricted.
        llama_sampler_accept(smpl, 1);
        CHECK(!llama_sampler_reasoning_budget_get_in_think(smpl));
        {
            auto cur = make_candidates(pieces.size(), 3.0f);
            llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
            llama_sampler_apply(smpl, &cur_p);
            for (size_t i = 0; i < cur.size(); ++i) {
                CHECK_NEAR(cur[i].logit, 3.0f, 1e-6f);
            }
        }
        llama_sampler_free(smpl);
    }

    // 2. Dynamic <think> entry + early </think> before budget never forces another </think>.
    {
        llama_sampler * smpl = llama_sampler_init_reasoning_budget_from_pieces(pieces, 2);
        CHECK(!llama_sampler_reasoning_budget_get_in_think(smpl));
        llama_sampler_accept(smpl, 0); // <think>
        CHECK(llama_sampler_reasoning_budget_get_in_think(smpl));
        llama_sampler_accept(smpl, 2); // 1 thought token
        llama_sampler_accept(smpl, 1); // </think> early
        CHECK(!llama_sampler_reasoning_budget_get_in_think(smpl));

        auto cur = make_candidates(pieces.size(), 4.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smpl, &cur_p);
        for (size_t i = 0; i < cur.size(); ++i) {
            CHECK_NEAR(cur[i].logit, 4.0f, 1e-6f);
        }
        llama_sampler_free(smpl);
    }

    // 3. CLI flag --reasoning-budget accepts positive token budgets (e.g. 500) alongside -1 and 0.
    {
        common_params params;
        const char * argv[] = { "llama-cli", "-m", "dummy.gguf", "--reasoning-budget", "500" };
        const bool ok = common_params_parse(5, const_cast<char **>(argv), params, LLAMA_EXAMPLE_CLI);
        CHECK(ok);
        CHECK(params.reasoning_budget == 500);
        CHECK(params.sampling.reasoning_budget == 500);
    }

    std::cout << "[test-server-reasoning-penalty] reasoning_budget sampler & CLI tests passed!" << std::endl;
}

static void test_inkling2_reasoning_and_chat_format() {
    // 1. think_branch_penalty triggers on Inkling-2 <|content_thinking|> and exits on <|end_message|>
    {
        std::vector<std::string> pieces = {
            "<|content_thinking|>", // 0
            "<|end_message|>",      // 1
            "<|content_text|>",     // 2
            " Wait",                // 3
            " hello",               // 4
        };
        llama_sampler * smpl = llama_sampler_init_think_branch_penalty_from_pieces(pieces, 2.0f);
        CHECK(!llama_sampler_think_branch_penalty_get_in_think(smpl));
        llama_sampler_accept(smpl, 0); // <|content_thinking|>
        CHECK(llama_sampler_think_branch_penalty_get_in_think(smpl));

        auto cur = make_candidates(pieces.size(), 5.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smpl, &cur_p);
        CHECK_NEAR(cur[3].logit, 3.0f, 1e-5f); // " Wait" penalized
        CHECK_NEAR(cur[4].logit, 5.0f, 1e-5f); // " hello" untouched

        llama_sampler_accept(smpl, 1); // <|end_message|>
        CHECK(!llama_sampler_think_branch_penalty_get_in_think(smpl));
        llama_sampler_free(smpl);
    }

    // 2. reasoning_budget caps <|content_thinking|> and forces <|end_message|>
    {
        std::vector<std::string> pieces = {
            "<|content_thinking|>", // 0
            "<|end_message|>",      // 1
            " step",                // 2
            " done",                // 3
        };
        llama_sampler * smpl = llama_sampler_init_reasoning_budget_from_pieces(pieces, 2);
        llama_sampler_accept(smpl, 0); // enter thinking
        llama_sampler_accept(smpl, 2); // token 1
        llama_sampler_accept(smpl, 2); // token 2 -> budget exhausted

        auto cur = make_candidates(pieces.size(), 3.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smpl, &cur_p);
        CHECK(cur[1].logit > -INFINITY);      // <|end_message|> preserved
        CHECK(cur[2].logit == -INFINITY);     // non-close masked out
        CHECK(cur[3].logit == -INFINITY);
        llama_sampler_free(smpl);
    }

    // 2b. reasoning_budget == 0 hard-masks <|content_thinking|> while preserving tool/text tokens
    {
        std::vector<std::string> pieces = {
            "<|content_thinking|>", // 0
            "<|content_text|>",     // 1
            "read_file",            // 2
        };
        llama_sampler * smpl = llama_sampler_init_reasoning_budget_from_pieces(pieces, 0);
        auto cur = make_candidates(pieces.size(), 3.0f);
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smpl, &cur_p);
        CHECK(cur[0].logit == -INFINITY); // <|content_thinking|> blocked
        CHECK(cur[1].logit > -INFINITY);  // <|content_text|> preserved
        CHECK(cur[2].logit > -INFINITY);  // tool name preserved
        llama_sampler_free(smpl);
    }

    // 3. COMMON_CHAT_FORMAT_INKLING2 parses thinking + text + tool calls cleanly
    {
        common_chat_parser_params syntax;
        syntax.format = COMMON_CHAT_FORMAT_INKLING2;
        syntax.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;

        const std::string raw =
            "<|message_model|><|content_thinking|>Let me check 2+2.<|end_message|>"
            "<|message_model|><|content_text|>4<|end_message|><|content_model_end_sampling|>";
        auto msg = common_chat_parse(raw, /*is_partial=*/ false, syntax);
        CHECK(msg.reasoning_content == "Let me check 2+2.");
        CHECK(msg.content == "4");

        // No-think prefilled output (no leading <|message_model|><|content_text|>)
        const std::string direct = "def add(a, b): return a + b<|end_message|><|content_model_end_sampling|>";
        auto msg_direct = common_chat_parse(direct, /*is_partial=*/ false, syntax);
        CHECK(msg_direct.reasoning_content.empty());
        CHECK(msg_direct.content == "def add(a, b): return a + b");

        // Tool invocation channel
        const std::string tool_raw =
            "<|message_model|><|content_thinking|>Need search<|end_message|>"
            "<|message_model|>search_files<|content_invoke_tool_json|>{\"name\":\"search_files\",\"args\":{\"pattern\":\"*.py\"}}<|end_message|><|content_model_end_sampling|>";
        auto msg_tool = common_chat_parse(tool_raw, /*is_partial=*/ false, syntax);
        CHECK(msg_tool.reasoning_content == "Need search");
        CHECK(msg_tool.tool_calls.size() == 1);
        CHECK(msg_tool.tool_calls[0].name == "search_files");
        CHECK(msg_tool.tool_calls[0].arguments == "{\"pattern\":\"*.py\"}");
    }

    std::cout << "[test-server-reasoning-penalty] Inkling-2 reasoning & chat parser tests passed!" << std::endl;
}

int main() {
    common_log_set_verbosity_thold(-1);

    test_think_branch_penalty_state_machine();
    test_real_vocab_and_cli_arg();
    test_reasoning_effort_endpoints();
    test_reasoning_budget_sampler();
    test_inkling2_reasoning_and_chat_format();

    std::cout << "[test-server-reasoning-penalty] All tests passed!" << std::endl;
    return 0;
}
