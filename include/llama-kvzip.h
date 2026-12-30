#pragma once

#include <cstdint>
#include <vector>

//
// Llama Hybrid-CLS-v3: KVzip / FastKVzip Query-Agnostic KV Compression
//
// Auto-engages on long prefilled/composed contexts (>= min_tokens, default 16,384)
// and stacks cleanly with OSCAR2 2-bit KV pages + StateQuant DeltaNet SSM compression:
//   - Query-agnostic context-reconstruction importance scoring (attention-norm energy
//     combined with key-diversity, uniqueness vs peer redundancy, and rare-token TF-IDF saliency)
//   - Always preserves leading BOS sink pools + recent rolling window pools + pinned pools
//   - RULER drift guard: verifies salient-energy-weighted context-reconstruction cosine similarity
//     and automatically widens keep_ratio if cosine drops below `min_recon_cosine` (default 0.85,
//     overridable via `LLAMA_KVZIP_MIN_RECON_COSINE`)
//

struct llama_kvzip_config {
    bool     enabled          = true;
    uint32_t min_tokens       = 16384; // env: LLAMA_KVZIP_MIN_TOKENS
    float    keep_ratio       = 0.35f; // env: LLAMA_KVZIP_KEEP_RATIO (clamped [0.05, 1.0])
    uint32_t sink_pools       = 2;     // always preserve leading BOS sink pools
    uint32_t recent_pools     = 4;     // always preserve trailing recent window pools
    float    min_recon_cosine = 0.85f; // env: LLAMA_KVZIP_MIN_RECON_COSINE (RULER drift guard)
    float    widen_step       = 0.10f; // keep_ratio increment when drift guard triggers
};

struct llama_kvzip_pool_descriptor {
    uint32_t           pool_id = 0;
    std::vector<float> key_signature; // pooled key vector (dim D)
    float              attn_norm    = 1.0f; // query-agnostic attention/key energy
    bool               pinned       = false;
    float              token_rarity = 0.0f; // optional corpus TF-IDF / rare-token uniqueness saliency (>= 0)
};

struct llama_kvzip_result {
    bool                  applied               = false;
    uint32_t              total_pools           = 0;
    uint32_t              kept_pools            = 0;
    uint32_t              pruned_pools          = 0;
    float                 effective_keep_ratio  = 1.0f;
    float                 reconstruction_cosine = 1.0f;
    uint32_t              widen_iterations      = 0;
    std::vector<uint32_t> kept_pool_ids;
    std::vector<uint32_t> pruned_pool_ids;
    std::vector<float>    importance_scores;
};

// Parse KVzip configuration from environment:
//   LLAMA_KVZIP_ENABLED          (default 1)
//   LLAMA_KVZIP_MIN_TOKENS       (default 16384)
//   LLAMA_KVZIP_KEEP_RATIO       (default 0.35)
//   LLAMA_KVZIP_MIN_RECON_COSINE (default 0.85)
llama_kvzip_config llama_kvzip_config_from_env();

// Run query-agnostic KVzip pool selection with BOS/recent preservation and RULER drift guard.
llama_kvzip_result llama_kvzip_compress(
        const std::vector<llama_kvzip_pool_descriptor> & pools,
        uint32_t                                              total_tokens,
        const llama_kvzip_config &                       cfg);
