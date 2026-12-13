#include "server-diffusion-train.h"

#include <cstdio>

int main() {
    using json = nlohmann::ordered_json;
    // Old plans can have valid bucket geometry and the same model hash; neither
    // establishes that their latent bytes use the corrected encoder contract.
    const json base = {{"resolution", 512}, {"items", json::array()},
                       {"encode_model_sha256", "unchanged-model-hash"}};
    std::vector<json> rejected = {base, nullptr, json::array(), "qwen-vae-mean-v2"};
    for (const json & value : std::vector<json>{nullptr, 2, true, json::array(), json::object(),
                                               "", "qwen-vae-mean-v1", "qwen-vae-mean-v3"}) {
        json plan = base;
        plan["latent_encoding"] = value;
        rejected.push_back(plan);
    }
    for (const json & plan : rejected) {
        std::string err;
        if (diffusion_train_validate_latent_encoding(plan, err) ||
            err.find("preprocess the original images again") == std::string::npos) {
            fprintf(stderr, "FAILED: unsafe plan accepted or missing recovery instruction: %s\n",
                    plan.dump().c_str());
            return 1;
        }
    }
    json current = base;
    current["latent_encoding"] = "qwen-vae-mean-v2";
    std::string err = "stale error";
    if (!diffusion_train_validate_latent_encoding(current, err) || !err.empty()) {
        fprintf(stderr, "FAILED: current encoding rejected: %s\n", err.c_str());
        return 1;
    }
    puts("PASSED: training latent encoding validation");
    return 0;
}
