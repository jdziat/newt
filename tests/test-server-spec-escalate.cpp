// Unit & end-to-end integration tests for Cross-Precision Speculative Escalation server plumbing:
//   1. CLI flag parsing (`--spec-escalate`, `--spec-escalate-verifier-url`, `--spec-escalate-verifier-api-key`,
//      `--spec-escalate-depth-min/max/init`, `--spec-escalate-branch`, `--spec-escalate-max-nodes`,
//      `--spec-escalate-divergence-log`) + defaults & bounds clamping.
//   2. Wire-protocol JSON serialization / deserialization for `POST /v1/spec/verify-tree`
//      (both dense and sparse top-K encodings, plus malformed tree rejection).
//   3. Thread-safe Silver-Bullet / OPDVR divergence JSONL logger (`server_spec_divergence_logger`).
//   4. Live local-loopback `httplib::Server` mock high-precision verifier driving
//      `server_spec_escalate_session` end-to-end:
//        - 100% lossless verifier-identical greedy output over 48 tokens (dense + sparse top-K)
//        - Branching tree rescue (`tree_rescued_divergences > 0`) + divergence JSONL emission
//        - AIMD depth controller upward & downward adaptation
//        - Bearer token authentication enforcement & clean HTTP error handling
//        - Telemetry JSON export (`spec_escalate_stats_to_json`) and `result_timings::to_json()`

#include "arg.h"
#include "common.h"
#include "server-spec-escalate.h"
#include "server-task.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL %s:%d (%s): ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__); \
            fprintf(stderr, "\n"); \
            g_failures++; \
        } \
    } while (0)

namespace {

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t hash_prefix(const std::vector<int32_t> & prefix) {
    uint64_t h = 0x243f6a8885a308d3ULL ^ (uint64_t) prefix.size();
    const size_t start = (prefix.size() > 8) ? (prefix.size() - 8) : 0;
    for (size_t i = start; i < prefix.size(); ++i) {
        h = splitmix64(h ^ ((uint64_t) (uint32_t) prefix[i] + 0x9e3779b9ULL * (i + 1)));
    }
    return h;
}

static int32_t argmax_vec(const std::vector<float> & logits) {
    int32_t best = 0;
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > logits[(size_t) best]) {
            best = (int32_t) i;
        }
    }
    return best;
}

static std::vector<float> synth_verifier_logits(const std::vector<int32_t> & seq, int32_t n_vocab) {
    const uint64_t h = hash_prefix(seq);
    std::vector<float> logits((size_t) n_vocab, 0.0f);
    for (int32_t v = 0; v < n_vocab; ++v) {
        const uint64_t hv = splitmix64(h ^ ((uint64_t) v * 0x517cc1b727220a95ULL));
        const float u = (float) (hv & 0xFFFFULL) / 65535.0f;
        logits[(size_t) v] = -2.0f + 2.5f * u;
    }
    const int32_t top1 = (int32_t) (h % (uint64_t) n_vocab);
    const int32_t top2 = (top1 + 1 + (int32_t) ((h >> 8) % (uint64_t) (n_vocab - 1))) % n_vocab;
    logits[(size_t) top1] = 5.0f;
    logits[(size_t) top2] = 3.1f;
    return logits;
}

// Simulated fast 1-bit drafter:
//   mode 0 (noisy 1-bit): matches verifier top-1 on most positions; flips top-1/top-2 on `pos % 5 == 2`
//                         so a width-2 speculative tree rescues divergences while triggering divergence events.
//   mode 1 (perfect):     matches verifier argmax everywhere (drives AIMD depth upward).
//   mode 2 (adversarial): always picks wrong token (drives AIMD depth downward).
static std::vector<float> synth_draft_logits(const std::vector<int32_t> & seq, int32_t n_vocab, int mode) {
    const std::vector<float> v = synth_verifier_logits(seq, n_vocab);
    const int32_t v_top1 = argmax_vec(v);
    const uint64_t h = hash_prefix(seq);
    const int32_t alt1 = (v_top1 + 1 + (int32_t) ((h >> 12) % (uint64_t) (n_vocab - 1))) % n_vocab;
    const int32_t alt2 = (v_top1 + 2 + (int32_t) ((h >> 20) % (uint64_t) (n_vocab - 2))) % n_vocab;

    std::vector<float> d((size_t) n_vocab, -1.0f);
    if (mode == 1) {
        d[(size_t) v_top1] = 4.5f;
        d[(size_t) alt1]   = 1.5f;
        return d;
    }
    if (mode == 2) {
        d[(size_t) alt1]   = 4.5f;
        d[(size_t) alt2]   = 3.5f;
        d[(size_t) v_top1] = -3.0f;
        return d;
    }

    // mode 0: noisy 1-bit draft
    const size_t pos = seq.size();
    if (pos % 5 == 2) {
        // Runner-up is true verifier top-1 -> rescued when branch >= 2
        d[(size_t) alt1]   = 3.4f;
        d[(size_t) v_top1] = 2.8f;
    } else if (pos % 11 == 7) {
        // Complete miss -> rejection + correction token
        d[(size_t) alt1]   = 3.4f;
        d[(size_t) alt2]   = 2.6f;
        d[(size_t) v_top1] = 0.2f;
    } else {
        d[(size_t) v_top1] = 3.8f;
        d[(size_t) alt1]   = 2.0f;
    }
    return d;
}

static bool parse_args_helper(const std::vector<std::string> & args, common_params & params) {
    std::vector<std::string> storage = args;
    std::vector<char *> argv;
    argv.reserve(storage.size());
    for (auto & s : storage) {
        argv.push_back(s.data());
    }
    return common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER);
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Test 1: CLI Flag Parsing
// ---------------------------------------------------------------------------------------------------------------------

static void test_cli_flag_parsing() {
    printf("[1] Testing --spec-escalate* CLI flag parsing...\n");

    // Defaults
    {
        common_params params;
        CHECK(params.spec_escalate.enabled == false, "expected spec_escalate.enabled default false");
        CHECK(params.spec_escalate.verifier_url.empty(), "expected verifier_url default empty");
        CHECK(params.spec_escalate.verifier_api_key.empty(), "expected verifier_api_key default empty");
        CHECK(params.spec_escalate.depth_min == 1, "expected depth_min default 1, got %d", params.spec_escalate.depth_min);
        CHECK(params.spec_escalate.depth_max == 16, "expected depth_max default 16, got %d", params.spec_escalate.depth_max);
        CHECK(params.spec_escalate.depth_init == 6, "expected depth_init default 6, got %d", params.spec_escalate.depth_init);
        CHECK(params.spec_escalate.branch == 2, "expected branch default 2, got %d", params.spec_escalate.branch);
        CHECK(params.spec_escalate.max_nodes == 24, "expected max_nodes default 24, got %d", params.spec_escalate.max_nodes);
        CHECK(params.spec_escalate.divergence_log.empty(), "expected divergence_log default empty");
    }

    // Explicit flag overrides
    {
        common_params params;
        const bool ok = parse_args_helper({
            "llama-server",
            "--spec-escalate",
            "--spec-escalate-verifier-url",     "http://strix-halo:8080",
            "--spec-escalate-verifier-api-key", "sk-verifier-secret",
            "--spec-escalate-depth-min",        "2",
            "--spec-escalate-depth-max",        "12",
            "--spec-escalate-depth-init",       "5",
            "--spec-escalate-branch",           "3",
            "--spec-escalate-max-nodes",        "30",
            "--spec-escalate-divergence-log",   "/tmp/opdvr-div.jsonl",
        }, params);
        CHECK(ok, "common_params_parse failed for valid --spec-escalate flags");
        CHECK(params.spec_escalate.enabled == true, "expected spec_escalate.enabled == true");
        CHECK(params.spec_escalate.verifier_url == "http://strix-halo:8080",
              "verifier_url mismatch: '%s'", params.spec_escalate.verifier_url.c_str());
        CHECK(params.spec_escalate.verifier_api_key == "sk-verifier-secret",
              "verifier_api_key mismatch: '%s'", params.spec_escalate.verifier_api_key.c_str());
        CHECK(params.spec_escalate.depth_min == 2, "depth_min mismatch: %d", params.spec_escalate.depth_min);
        CHECK(params.spec_escalate.depth_max == 12, "depth_max mismatch: %d", params.spec_escalate.depth_max);
        CHECK(params.spec_escalate.depth_init == 5, "depth_init mismatch: %d", params.spec_escalate.depth_init);
        CHECK(params.spec_escalate.branch == 3, "branch mismatch: %d", params.spec_escalate.branch);
        CHECK(params.spec_escalate.max_nodes == 30, "max_nodes mismatch: %d", params.spec_escalate.max_nodes);
        CHECK(params.spec_escalate.divergence_log == "/tmp/opdvr-div.jsonl",
              "divergence_log mismatch: '%s'", params.spec_escalate.divergence_log.c_str());
    }

    // Bounds clamping (depth_init outside [depth_min, depth_max])
    {
        common_params params;
        const bool ok = parse_args_helper({
            "llama-server",
            "--spec-escalate",
            "--spec-escalate-depth-min",  "3",
            "--spec-escalate-depth-max",  "7",
            "--spec-escalate-depth-init", "15",
        }, params);
        CHECK(ok, "common_params_parse failed for clamped depth bounds");
        CHECK(params.spec_escalate.depth_init == 7, "expected depth_init clamped to 7, got %d", params.spec_escalate.depth_init);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Test 2: Wire Protocol JSON Round-Trip (/v1/spec/verify-tree)
// ---------------------------------------------------------------------------------------------------------------------

static void test_verify_tree_json_roundtrip() {
    printf("[2] Testing /v1/spec/verify-tree JSON request & response round-trip...\n");

    // Valid request round-trip
    {
        server_spec_verify_tree_request req;
        req.prefix_tokens = { 1, 5, 9, 13 };
        req.tree_tokens   = { 20, 21, 22, 23, 24 };
        req.tree_parents  = { -1,  0,  0,  1,  2 };
        req.top_k         = 8;

        const json j = server_spec_verify_tree_request_to_json(req);
        server_spec_verify_tree_request parsed;
        std::string err;
        const bool ok = server_spec_verify_tree_request_from_json(j, parsed, err);
        CHECK(ok, "request round-trip failed: %s", err.c_str());
        CHECK(parsed.prefix_tokens == req.prefix_tokens, "prefix_tokens mismatch");
        CHECK(parsed.tree_tokens == req.tree_tokens, "tree_tokens mismatch");
        CHECK(parsed.tree_parents == req.tree_parents, "tree_parents mismatch");
        CHECK(parsed.top_k == req.top_k, "top_k mismatch");
    }

    // Reject invalid tree topology (root parent != -1 or cycle/non-topological parent)
    {
        server_spec_verify_tree_request bad;
        std::string err;
        const json j_bad_root = {
            {"prefix_tokens", {1, 2}},
            {"tree_tokens",   {10, 11}},
            {"tree_parents",  {0, 0}},
        };
        CHECK(!server_spec_verify_tree_request_from_json(j_bad_root, bad, err),
              "expected invalid root parent to be rejected");

        const json j_bad_topo = {
            {"prefix_tokens", {1, 2}},
            {"tree_tokens",   {10, 11, 12}},
            {"tree_parents",  {-1, 2, 0}},
        };
        CHECK(!server_spec_verify_tree_request_from_json(j_bad_topo, bad, err),
              "expected non-topological parent to be rejected");
    }

    // Dense & sparse top-K response packing + JSON round-trip + unpack
    constexpr int32_t N = 4;
    constexpr int32_t V = 32;
    std::vector<float> logits((size_t) N * (size_t) V);
    for (int32_t u = 0; u < N; ++u) {
        auto row = synth_verifier_logits({ 1, 2, u }, V);
        std::copy(row.begin(), row.end(), logits.begin() + static_cast<std::ptrdiff_t>((size_t) u * (size_t) V));
    }

    // Dense (top_k = 0)
    {
        const auto packed = server_spec_pack_verify_logits(logits.data(), N, V, /*top_k=*/0);
        CHECK(packed.is_dense, "expected dense encoding for top_k=0");
        const json j = server_spec_verify_tree_response_to_json(packed);
        server_spec_verify_tree_response decoded;
        std::string err;
        CHECK(server_spec_verify_tree_response_from_json(j, decoded, err), "dense decode failed: %s", err.c_str());
        std::vector<float> unpacked;
        CHECK(server_spec_unpack_verify_logits(decoded, N, V, unpacked, err), "dense unpack failed: %s", err.c_str());
        CHECK(unpacked.size() == logits.size(), "dense unpacked size mismatch");
        for (size_t i = 0; i < logits.size(); ++i) {
            CHECK(std::fabs(unpacked[i] - logits[i]) < 1e-4f, "dense logit mismatch at %zu", i);
        }
    }

    // Sparse top-K (top_k = 6)
    {
        const auto packed = server_spec_pack_verify_logits(logits.data(), N, V, /*top_k=*/6);
        CHECK(!packed.is_dense, "expected sparse encoding for top_k=6 < V=32");
        const json j = server_spec_verify_tree_response_to_json(packed);
        server_spec_verify_tree_response decoded;
        std::string err;
        CHECK(server_spec_verify_tree_response_from_json(j, decoded, err), "sparse decode failed: %s", err.c_str());
        std::vector<float> unpacked;
        CHECK(server_spec_unpack_verify_logits(decoded, N, V, unpacked, err), "sparse unpack failed: %s", err.c_str());
        for (int32_t u = 0; u < N; ++u) {
            std::vector<float> orig(logits.begin() + (size_t) u * V, logits.begin() + (size_t) (u + 1) * V);
            std::vector<float> recon(unpacked.begin() + (size_t) u * V, unpacked.begin() + (size_t) (u + 1) * V);
            CHECK(argmax_vec(orig) == argmax_vec(recon), "sparse top-K changed argmax at node %d", u);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Test 3: Divergence JSONL Logger
// ---------------------------------------------------------------------------------------------------------------------

static void test_divergence_jsonl_logger() {
    printf("[3] Testing thread-safe divergence JSONL logger...\n");

    const std::filesystem::path tmp_path =
            std::filesystem::temp_directory_path() / "test_llama_spec_escalate_div.jsonl";
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);

    {
        server_spec_divergence_logger logger(tmp_path.string());
        CHECK(logger.enabled(), "logger should be enabled for non-empty path");

        llama_spec_divergence_event ev1;
        ev1.position             = 10;
        ev1.node_depth           = 1;
        ev1.draft_token          = 7;
        ev1.verifier_token       = 19;
        ev1.verifier_argmax      = 19;
        ev1.draft_prob_at_ver    = 0.12f;
        ev1.verifier_prob_at_ver = 0.85f;
        ev1.kl_div               = 1.75f;
        ev1.accepted_via_branch  = true;

        llama_spec_divergence_event ev2 = ev1;
        ev2.position            = 14;
        ev2.accepted_via_branch = false;

        CHECK(logger.log(ev1, 0, "qwen3-1bit"), "logger.log(ev1) failed");
        CHECK(logger.log(ev2, 0, "qwen3-1bit"), "logger.log(ev2) failed");
        CHECK(logger.events_written() == 2, "expected 2 written events, got %llu",
              (unsigned long long) logger.events_written());
    }

    std::ifstream ifs(tmp_path);
    CHECK(ifs.is_open(), "failed to read divergence JSONL file");
    std::vector<json> rows;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) {
            rows.push_back(json::parse(line));
        }
    }
    ifs.close();
    std::filesystem::remove(tmp_path, ec);

    CHECK(rows.size() == 2, "expected 2 JSONL lines, got %zu", rows.size());
    if (rows.size() == 2) {
        CHECK(rows[0].at("position").get<int32_t>() == 10, "ev1 position mismatch");
        CHECK(rows[0].at("draft_token").get<int32_t>() == 7, "ev1 draft_token mismatch");
        CHECK(rows[0].at("verifier_token").get<int32_t>() == 19, "ev1 verifier_token mismatch");
        CHECK(rows[0].at("accepted_via_branch").get<bool>() == true, "ev1 accepted_via_branch mismatch");
        CHECK(std::fabs(rows[0].at("kl_div").get<float>() - 1.75f) < 1e-4f, "ev1 kl_div mismatch");
        CHECK(rows[1].at("position").get<int32_t>() == 14, "ev2 position mismatch");
        CHECK(rows[1].at("accepted_via_branch").get<bool>() == false, "ev2 accepted_via_branch mismatch");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Test 4: Live Loopback httplib::Server Mock Verifier Driving server_spec_escalate_session End-to-End
// ---------------------------------------------------------------------------------------------------------------------

static void test_loopback_http_verifier_end_to_end() {
    printf("[4] Testing live loopback httplib::Server mock verifier + server_spec_escalate_session E2E...\n");

    constexpr int32_t V     = 48;
    constexpr int32_t N_GEN = 48;
    const std::string k_api_key = "test-strix-halo-bearer-key";
    std::atomic<uint64_t> server_verify_hits{0};

    httplib::Server srv;
    srv.Post("/v1/spec/verify-tree", [&](const httplib::Request & req, httplib::Response & res) {
        const std::string auth = req.get_header_value("Authorization");
        if (auth != "Bearer " + k_api_key) {
            res.status = 401;
            res.set_content("{\"error\":{\"message\":\"unauthorized\"}}", "application/json");
            return;
        }

        server_spec_verify_tree_request vreq;
        std::string err;
        try {
            const json body = json::parse(req.body);
            if (!server_spec_verify_tree_request_from_json(body, vreq, err)) {
                res.status = 400;
                res.set_content(json{{"error", err}}.dump(), "application/json");
                return;
            }
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
            return;
        }

        llama_spec_tree tree;
        if (!server_spec_tree_from_arrays(vreq.tree_tokens, vreq.tree_parents, tree, err)) {
            res.status = 400;
            res.set_content(json{{"error", err}}.dump(), "application/json");
            return;
        }

        const int32_t N = tree.n_nodes();
        std::vector<float> logits((size_t) N * (size_t) V, 0.0f);
        for (int32_t u = 0; u < N; ++u) {
            std::vector<int32_t> seq = vreq.prefix_tokens;
            for (int32_t p : tree.path_to_node(u)) {
                seq.push_back(tree.token_ids[(size_t) p]);
            }
            const auto row = synth_verifier_logits(seq, V);
            std::copy(row.begin(), row.end(), logits.begin() + static_cast<std::ptrdiff_t>((size_t) u * (size_t) V));
        }

        const auto packed = server_spec_pack_verify_logits(logits.data(), N, V, vreq.top_k);
        server_verify_hits.fetch_add(1);
        res.status = 200;
        res.set_content(server_spec_verify_tree_response_to_json(packed).dump(), "application/json");
    });

    const int port = srv.bind_to_any_port("127.0.0.1");
    CHECK(port > 0, "failed to bind loopback httplib::Server");
    if (port <= 0) {
        return;
    }

    std::thread srv_thread([&]() {
        srv.listen_after_bind();
    });

    for (int tries = 0; tries < 200 && !srv.is_running(); ++tries) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(srv.is_running(), "loopback httplib::Server failed to start");

    const std::string verifier_url = "http://127.0.0.1:" + std::to_string(port);

    // Ground-truth standalone high-precision verifier output
    const std::vector<int32_t> init_prefix = { 4, 11, 23 };
    const int32_t              init_anchor = 31;
    std::vector<int32_t> ref_tokens;
    {
        std::vector<int32_t> seq = init_prefix;
        int32_t cur = init_anchor;
        for (int32_t t = 0; t < N_GEN; ++t) {
            seq.push_back(cur);
            const auto logits = synth_verifier_logits(seq, V);
            const int32_t next_tok = argmax_vec(logits);
            ref_tokens.push_back(next_tok);
            cur = next_tok;
        }
    }

    // 4a. Lossless E2E run with noisy 1-bit drafter, sparse top-K=12, branching width=2, divergence JSONL
    const std::filesystem::path div_path =
            std::filesystem::temp_directory_path() / "test_llama_server_spec_e2e_div.jsonl";
    std::error_code ec;
    std::filesystem::remove(div_path, ec);

    {
        auto div_logger = std::make_shared<server_spec_divergence_logger>(div_path.string());

        server_spec_escalate_session_config scfg;
        scfg.n_vocab             = V;
        scfg.beam_width          = 2;
        scfg.max_tree_nodes      = 24;
        scfg.depth_min           = 1;
        scfg.depth_max           = 12;
        scfg.depth_init          = 5;
        scfg.enable_aimd         = true;
        scfg.auto_measure_alpha  = false;
        scfg.latency_ratio_alpha = 12.0;
        scfg.verifier_url        = verifier_url;
        scfg.verifier_api_key    = k_api_key;
        scfg.verifier_top_k      = 12; // exercise sparse top-K packing over HTTP!
        scfg.verifier_timeout_ms = 10000;
        scfg.slot_id             = 0;
        scfg.model_name          = "mock-littlebit-1bit";
        scfg.divergence_logger   = div_logger;

        // Custom drafter capturing committed prefix from the session via a pointer set below
        server_spec_escalate_session * sess_ptr = nullptr;
        auto drafter = [&](const llama_spec_tree & tree,
                           int32_t                      node_idx,
                           int32_t                      /*n_past*/,
                           std::vector<float> &         out_logits) -> bool {
            std::vector<int32_t> seq = sess_ptr->committed_prefix();
            for (int32_t p : tree.path_to_node(node_idx)) {
                seq.push_back(tree.token_ids[(size_t) p]);
            }
            out_logits = synth_draft_logits(seq, V, /*mode=*/0);
            return true;
        };

        auto sess = server_spec_escalate_session::create_remote_with_drafter(scfg, drafter);
        CHECK(sess != nullptr, "failed to create remote session");
        sess_ptr = sess.get();

        CHECK(sess->begin_sequence(init_prefix, /*temperature=*/0.0f, /*seed=*/42, /*draft_kv_already_synced=*/true),
              "begin_sequence failed");

        std::vector<int32_t> got_tokens;
        int32_t anchor = init_anchor;
        while ((int32_t) got_tokens.size() < N_GEN) {
            const int32_t remaining = N_GEN - (int32_t) got_tokens.size();
            auto step_res = sess->step(anchor, remaining, -1);
            CHECK(step_res.ok, "remote verify step failed: %s", sess->last_error().c_str());
            if (!step_res.ok) {
                break;
            }
            for (int32_t tok : step_res.verify.accepted_tokens) {
                got_tokens.push_back(tok);
            }
            anchor = step_res.next_anchor;
        }

        CHECK(got_tokens == ref_tokens, "remote HTTP spec-escalate output diverged from standalone verifier");
        CHECK(server_verify_hits.load() == sess->stats().verify_calls,
              "HTTP verify hit count mismatch (%llu vs %llu)",
              (unsigned long long) server_verify_hits.load(),
              (unsigned long long) sess->stats().verify_calls);
        CHECK(sess->stats().verify_calls < (uint64_t) N_GEN,
              "expected fewer verify calls than N_GEN (%llu vs %d)",
              (unsigned long long) sess->stats().verify_calls, N_GEN);
        CHECK(sess->stats().mean_accepted_per_verify > 2.0,
              "expected mean_accepted_per_verify > 2.0, got %.3f", sess->stats().mean_accepted_per_verify);
        CHECK(sess->stats().divergence_events > 0, "expected > 0 divergence events");
        CHECK(sess->stats().tree_rescued_divergences > 0,
              "expected branching tree (width=2) to rescue >= 1 divergence");
        CHECK(div_logger->events_written() == sess->stats().divergence_events,
              "divergence JSONL count (%llu) != stats.divergence_events (%llu)",
              (unsigned long long) div_logger->events_written(),
              (unsigned long long) sess->stats().divergence_events);

        // Telemetry JSON export + result_timings integration
        const json tjson = sess->stats_json();
        CHECK(tjson.contains("verify_calls"),              "telemetry missing verify_calls");
        CHECK(tjson.contains("acceptance_rate"),           "telemetry missing acceptance_rate");
        CHECK(tjson.contains("mean_accepted_per_verify"),  "telemetry missing mean_accepted_per_verify");
        CHECK(tjson.contains("current_draft_depth"),       "telemetry missing current_draft_depth");
        CHECK(tjson.contains("divergence_events"),         "telemetry missing divergence_events");
        CHECK(tjson.contains("tree_rescued_divergences"),  "telemetry missing tree_rescued_divergences");
        CHECK(tjson.contains("effective_speedup_est"),     "telemetry missing effective_speedup_est");
        CHECK(tjson.at("effective_speedup_est").get<double>() > 1.0,
              "expected effective_speedup_est > 1.0, got %.3f",
              tjson.at("effective_speedup_est").get<double>());

        result_timings timings;
        timings.cache_n                = 0;
        timings.prompt_n               = 4;
        timings.prompt_ms              = 5.0;
        timings.prompt_per_token_ms    = 1.25;
        timings.prompt_per_second      = 800.0;
        timings.predicted_n            = N_GEN;
        timings.predicted_ms           = 100.0;
        timings.predicted_per_token_ms = 100.0 / N_GEN;
        timings.predicted_per_second   = N_GEN * 10.0;
        timings.spec_escalate          = tjson;

        const json timings_json = timings.to_json();
        CHECK(timings_json.contains("spec_escalate"), "result_timings::to_json missing spec_escalate");
        CHECK(timings_json.at("spec_escalate").at("verify_calls").get<uint64_t>() == sess->stats().verify_calls,
              "result_timings spec_escalate.verify_calls mismatch");

        printf("    E2E noisy-1bit (sparse top_k=12, W=2): %d tokens in %llu RPCs (mean=%.2f tok/rpc, acc=%.3f, div=%llu, rescued=%llu, speedup=%.2fx)\n",
               N_GEN,
               (unsigned long long) sess->stats().verify_calls,
               sess->stats().mean_accepted_per_verify,
               sess->stats().acceptance_rate,
               (unsigned long long) sess->stats().divergence_events,
               (unsigned long long) sess->stats().tree_rescued_divergences,
               sess->stats().effective_speedup_est);
    }
    std::filesystem::remove(div_path, ec);

    // 4b. AIMD depth adaptation: upward on perfect drafter, downward on adversarial drafter
    {
        server_spec_escalate_session_config scfg;
        scfg.n_vocab             = V;
        scfg.beam_width          = 1;
        scfg.max_tree_nodes      = 24;
        scfg.depth_min           = 1;
        scfg.depth_max           = 10;
        scfg.depth_init          = 2;
        scfg.enable_aimd         = true;
        scfg.auto_measure_alpha  = false;
        scfg.latency_ratio_alpha = 12.0;
        scfg.verifier_url        = verifier_url;
        scfg.verifier_api_key    = k_api_key;
        scfg.verifier_top_k      = 0; // dense encoding check

        server_spec_escalate_session * sess_ptr = nullptr;
        auto perfect_drafter = [&](const llama_spec_tree & tree,
                                   int32_t                      node_idx,
                                   int32_t                      /*n_past*/,
                                   std::vector<float> &         out_logits) -> bool {
            std::vector<int32_t> seq = sess_ptr->committed_prefix();
            for (int32_t p : tree.path_to_node(node_idx)) {
                seq.push_back(tree.token_ids[(size_t) p]);
            }
            out_logits = synth_draft_logits(seq, V, /*mode=*/1);
            return true;
        };

        auto sess_up = server_spec_escalate_session::create_remote_with_drafter(scfg, perfect_drafter);
        sess_ptr = sess_up.get();
        sess_up->begin_sequence(init_prefix, 0.0f, 42, true);
        int32_t anchor = init_anchor;
        for (int r = 0; r < 6; ++r) {
            auto st = sess_up->step(anchor, 32, -1);
            CHECK(st.ok, "AIMD upward step %d failed", r);
            anchor = st.next_anchor;
        }
        CHECK(sess_up->stats().current_draft_depth > scfg.depth_init,
              "expected AIMD depth to increase from %d under high acceptance, got %d",
              scfg.depth_init, sess_up->stats().current_draft_depth);

        // Downward adaptation under adversarial (0% acceptance) drafter
        scfg.depth_init = 8;
        auto bad_drafter = [&](const llama_spec_tree & tree,
                               int32_t                      node_idx,
                               int32_t                      /*n_past*/,
                               std::vector<float> &         out_logits) -> bool {
            std::vector<int32_t> seq = sess_ptr->committed_prefix();
            for (int32_t p : tree.path_to_node(node_idx)) {
                seq.push_back(tree.token_ids[(size_t) p]);
            }
            out_logits = synth_draft_logits(seq, V, /*mode=*/2);
            return true;
        };

        auto sess_dn = server_spec_escalate_session::create_remote_with_drafter(scfg, bad_drafter);
        sess_ptr = sess_dn.get();
        sess_dn->begin_sequence(init_prefix, 0.0f, 42, true);
        anchor = init_anchor;
        for (int r = 0; r < 6; ++r) {
            auto st = sess_dn->step(anchor, 32, -1);
            CHECK(st.ok, "AIMD downward step %d failed", r);
            anchor = st.next_anchor;
        }
        CHECK(sess_dn->stats().current_draft_depth < scfg.depth_init,
              "expected AIMD depth to decrease from %d under low acceptance, got %d",
              scfg.depth_init, sess_dn->stats().current_draft_depth);

        printf("    AIMD depth adaptation: 2 -> %d (high acc), 8 -> %d (low acc)\n",
               sess_up->stats().current_draft_depth,
               sess_dn->stats().current_draft_depth);
    }

    // 4c. Auth failure handling (wrong Bearer token -> clean error, no crash)
    {
        server_spec_escalate_session_config scfg;
        scfg.n_vocab             = V;
        scfg.beam_width          = 1;
        scfg.max_tree_nodes      = 8;
        scfg.depth_min           = 1;
        scfg.depth_max           = 4;
        scfg.depth_init          = 2;
        scfg.verifier_url        = verifier_url;
        scfg.verifier_api_key    = "wrong-key";
        scfg.verifier_timeout_ms = 5000;

        auto noop_drafter = [](const llama_spec_tree &, int32_t, int32_t, std::vector<float> & out) -> bool {
            out.assign((size_t) V, 0.0f);
            out[0] = 2.0f;
            return true;
        };

        auto sess = server_spec_escalate_session::create_remote_with_drafter(scfg, noop_drafter);
        sess->begin_sequence(init_prefix, 0.0f, 42, true);
        auto st = sess->step(init_anchor, 8, -1);
        CHECK(!st.ok, "expected HTTP 401 auth failure to return !ok");
        CHECK(!sess->last_error().empty() && sess->last_error().find("401") != std::string::npos,
              "expected last_error to mention HTTP 401, got '%s'", sess->last_error().c_str());
    }

    srv.stop();
    if (srv_thread.joinable()) {
        srv_thread.join();
    }
}

int main() {
    test_cli_flag_parsing();
    test_verify_tree_json_roundtrip();
    test_divergence_jsonl_logger();
    test_loopback_http_verifier_end_to_end();

    if (g_failures > 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    printf("ALL test-server-spec-escalate CHECKS PASSED\n");
    return 0;
}
