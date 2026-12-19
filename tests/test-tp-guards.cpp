// Tensor parallelism flags and the server restrictions (Task 3): --tp / --tp-rank / --tp-hub / --tp-listen-port / --tp-shares /
// --tp-wire / --tp-timeout-ms parse into common_params, and tp_apply_server_guards switches off everything the lockstep runtime
// cannot support (full-state prompt cache, speculation, context shift, cache reuse, >1 slot, warmup, embeddings, backend sampling, LoRA; and
// prompt reuse + context checkpoints only with LLAMA_TP_CKPT=0, since Task 19 gathers the recurrent shards to rank 0), logging "... is disabled under tensor parallelism" for each, and does nothing without --tp.
#include "arg.h"
#include "common.h"
#include "log.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static bool parse(common_params & p, std::vector<std::string> args) {
    std::vector<char *> argv;
    static std::string prog = "test";
    argv.push_back(prog.data());
    for (auto & a : args) argv.push_back(a.data());
    return common_params_parse((int) argv.size(), argv.data(), p, LLAMA_EXAMPLE_SERVER);
}

int main() {
    const char * op_ckpt = getenv("LLAMA_TP_CKPT");
    const std::string saved_ckpt = op_ckpt ? op_ckpt : "";
    // flags
    {
        common_params p;
        CHECK(parse(p, { "--tp", "3", "--tp-rank", "0", "--tp-listen-port", "39600", "--tp-shares", "0.4,0.3,0.3", "--tp-wire", "f16",
                         "--tp-timeout-ms", "5000", "--tp-collective-timeout-ms", "1234" }));
        CHECK(p.tp_enabled() && p.tp_n_ranks == 3 && p.tp_rank == 0 && p.tp_listen_port == 39600);
        CHECK(p.tp_shares.size() == 3 && p.tp_shares[0] == 0.4 && p.tp_wire == "f16" && p.tp_timeout_ms == 5000 && p.tp_collective_timeout_ms == 1234);
        common_params w;
        CHECK(parse(w, { "--tp", "3", "--tp-rank", "2", "--tp-hub", "198.51.100.2:39600" }));
        CHECK(w.tp_rank == 2 && w.tp_hub == "198.51.100.2:39600" && w.tp_wire == "f32"); // f32 is the default
        common_params off;
        CHECK(parse(off, {}));
        CHECK(!off.tp_enabled() && off.tp_n_ranks == 1);
        common_params bad;
        CHECK(!parse(bad, { "--tp-wire", "bf16" }));
        common_params bad2;
        CHECK(!parse(bad2, { "--tp-shares", "0.5,x" }));
        common_params bad3;
        CHECK(!parse(bad3, { "--tp", "0" }));
        // environment form
        setenv("LLAMA_ARG_TP", "2", 1);
        setenv("LLAMA_ARG_TP_RANK", "1", 1);
        common_params e;
        CHECK(parse(e, {}));
        CHECK(e.tp_n_ranks == 2 && e.tp_rank == 1);
        unsetenv("LLAMA_ARG_TP"); unsetenv("LLAMA_ARG_TP_RANK");
    }
    CHECK(tp_parse_shares("1,2,3").size() == 3 && tp_parse_shares("1,,3").empty() && tp_parse_shares("0,1").empty() && tp_parse_shares("").empty());
    {
        bool ok; CHECK(tp_parse_wire("f32", &ok) && ok); CHECK(!tp_parse_wire("f16", &ok) && ok); tp_parse_wire("x", &ok); CHECK(!ok);
        // q8 = F16 decode wire + 8-bit prefill wire, q8f32 = F32 decode wire + 8-bit prefill wire
        CHECK(!tp_parse_wire("q8", &ok) && ok && tp_wire_is_q8("q8")); CHECK(tp_parse_wire("q8f32", &ok) && ok && tp_wire_is_q8("q8f32"));
        CHECK(!tp_wire_is_q8("f16") && !tp_wire_is_q8("f32"));
        common_params q; CHECK(parse(q, { "--tp", "3", "--tp-wire", "q8" }) && q.tp_wire == "q8");
        common_params q2; CHECK(parse(q2, { "--tp", "3", "--tp-wire", "q8f32" }) && q2.tp_wire == "q8f32");
        // MTP works with the q8 wire (F16 decode wire) and is switched off with q8f32 (F32 decode wire)
        q.speculative.types = { COMMON_SPECULATIVE_TYPE_MTP }; q2.speculative.types = { COMMON_SPECULATIVE_TYPE_MTP };
        q.speculative.draft.mparams.path = "mtp.gguf"; q2.speculative.draft.mparams.path = "mtp.gguf";
        tp_apply_server_guards(q); tp_apply_server_guards(q2);
        CHECK(q.speculative.types.size() == 1 && q.speculative.types[0] == COMMON_SPECULATIVE_TYPE_MTP);
        CHECK(q2.speculative.types.size() == 1 && q2.speculative.types[0] == COMMON_SPECULATIVE_TYPE_NONE);
    }
    CHECK(!common_tp_build_hash().empty());

    // guards: a hostile configuration, everything ON
    {
        common_params p;
        CHECK(parse(p, { "--tp", "3", "--cache-ram", "4096", "--parallel", "4", "--context-shift", "--cache-reuse", "64", "--ctx-checkpoints", "8" }));
        p.speculative.types = { COMMON_SPECULATIVE_TYPE_MTP };
        p.warmup = true; p.embedding = true; p.sampling.backend_sampling = true; p.cache_prompt = true; p.kv_unified = true;
        common_adapter_lora_info l; l.path = "x.gguf"; l.scale = 1.f; p.lora_adapters.push_back(l);
        setenv("LLAMA_TP_CKPT", "1", 1); // the feature is on by default; the test pins it so an exported =0 cannot change the result
        const int n = tp_apply_server_guards(p);
        printf("guards changed %d settings\n", n);
        CHECK(n >= 8);
        CHECK(p.cache_ram_mib == 0 && !p.ctx_shift && p.n_cache_reuse == 0);
        CHECK(p.cache_prompt && p.n_ctx_checkpoints == 8); // Task 19: prefix reuse through rank-0 KDA checkpoints
        CHECK(p.n_parallel == 1 && !p.kv_unified && !p.warmup && !p.embedding && !p.sampling.backend_sampling && p.lora_adapters.empty());
        CHECK(p.speculative.types.size() == 1 && p.speculative.types[0] == COMMON_SPECULATIVE_TYPE_NONE);
        CHECK(tp_apply_server_guards(p) == 0); // idempotent: a second call changes nothing
    }
    // kill switch LLAMA_TP_CKPT=0: the old guards (prompt reuse and checkpoints off)
    {
        setenv("LLAMA_TP_CKPT", "0", 1);
        common_params p;
        CHECK(parse(p, { "--tp", "3", "--ctx-checkpoints", "8" }));
        p.cache_prompt = true;
        const int n = tp_apply_server_guards(p);
        printf("guards (LLAMA_TP_CKPT=0) changed %d settings\n", n);
        CHECK(!p.cache_prompt && p.n_ctx_checkpoints == 0);
        CHECK(tp_apply_server_guards(p) == 0);
        setenv("LLAMA_TP_CKPT", "1", 1); // anything but "0" leaves the feature on
        common_params q;
        CHECK(parse(q, { "--tp", "3", "--ctx-checkpoints", "8" }));
        q.cache_prompt = true;
        tp_apply_server_guards(q);
        CHECK(q.cache_prompt && q.n_ctx_checkpoints == 8);
        unsetenv("LLAMA_TP_CKPT");
    }
    // route / feature refusals under TP (review I1, I3): the explicit list, one message each, nothing refused without --tp
    {
        common_params p;
        CHECK(parse(p, { "--tp", "3" }));
        const char * refused[] = { "backend_sampling", "lora_adapters", "slot_save", "slot_restore", "training", "expert_profile" };
        for (const char * f : refused) {
            const std::string m = tp_refusal(p, f);
            printf("refused: %-17s -> %s\n", f, m.c_str());
            CHECK(!m.empty() && m.find("tensor parallelism") != std::string::npos);
        }
        CHECK(tp_refusal(p, "backend_sampling") == "backend sampling is not supported under tensor parallelism");
        // everything else keeps working: ordinary completions, slot erase, tokenize, props ...
        for (const char * f : { "completion", "slot_erase", "tokenize", "props", "embedding_other_model", "" }) CHECK(tp_refusal(p, f).empty());
        common_params off;
        CHECK(parse(off, {}));
        for (const char * f : refused) CHECK(tp_refusal(off, f).empty());
    }
    // without --tp nothing is touched
    {
        common_params p;
        CHECK(parse(p, { "--cache-ram", "4096", "--parallel", "4", "--context-shift", "--ctx-checkpoints", "8" }));
        const int cache = p.cache_ram_mib, par = p.n_parallel, ck = p.n_ctx_checkpoints; const bool shift = p.ctx_shift, warm = p.warmup;
        CHECK(tp_apply_server_guards(p) == 0);
        CHECK(p.cache_ram_mib == cache && p.n_parallel == par && p.n_ctx_checkpoints == ck && p.ctx_shift == shift && p.warmup == warm);
    }
    if (op_ckpt) setenv("LLAMA_TP_CKPT", saved_ckpt.c_str(), 1); else unsetenv("LLAMA_TP_CKPT"); // the operator's value back
    printf("test-tp-guards: PASS\n");
    return 0;
}
