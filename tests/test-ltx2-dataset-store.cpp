#include "../tools/server/ltx2-dataset-store.h"
#include <iostream>
#include <random>
#include <stdexcept>

static void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}
int main() {
    const auto root = std::filesystem::temp_directory_path() /
        ("ltx-dataset-roundtrip-" + std::to_string(std::random_device{}()));
    try {
        ltx2_dataset d{"d", "base", "encoder", "vae", {"reference"},
            {{"target", "pattern \"coat\"\nback\\side", -1, -1}},
            {{"anchor", "middle", 8, -1}}, {{"heldout", "evaluation", -1, 0.5}}};
        std::string error;
        {
            ltx2_dataset_store store(root);
            require(store.create(d, 25, 24, error), error.c_str());
            require(!store.create(d, 25, 24, error), "overwrote immutable dataset");
        }
        ltx2_dataset_store fresh(root);
        auto bytes = fresh.read("d");
        require(bytes.has_value(), "fresh store cannot read dataset");
        auto j = nlohmann::json::parse(*bytes);
        require(j.at("targets").at(0).at("caption") == d.targets[0].caption, "caption lost or incorrectly escaped");
        require(j.at("conditioning").at(0).at("asset_id") == "anchor", "anchor lost");
        require(j.at("conditioning").at(0).at("frame") == 8, "frame lost");
        require(j.at("evaluation").at(0).at("timestamp_seconds") == 0.5, "evaluation timestamp lost");
        require(j.at("base_model_sha256") == "base", "worker provenance key mismatch");
        require(j.at("reference_ids").at(0) == "reference", "reference lost");
        require(fresh.list() == std::vector<std::string>{"d"}, "listing mismatch");
        require(!fresh.read("../d"), "unsafe read accepted");
        d.id = "invalid";
        require(!fresh.create(d, 0, 24, error), "zero frames accepted");
        d.conditioning[0].timestamp = 1;
        require(!fresh.create(d, 25, 24, error), "ambiguous anchor accepted");
        d.conditioning[0].timestamp = -1;
        d.evaluation[0].timestamp = 1e300;
        require(!fresh.create(d, 25, 24, error), "overflow timestamp accepted");
        std::filesystem::remove_all(root);
        std::cout << "dataset round-trip and rejection checks passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << ex.what() << '\n';
        std::filesystem::remove_all(root);
        return 1;
    }
}
