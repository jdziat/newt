#include "../tools/server/ltx2-asset-store.h"
#include <iostream>
#include <cstdlib>
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

static void check(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}

int main() {
    char pattern[] = "/tmp/ltx2-asset-store-XXXXXX";
    const char * name = mkdtemp(pattern);
    if (!name) return 1;
    const std::filesystem::path d(name);
    try {
        ltx2_asset_store s(d);
        ltx2_asset_manifest m{"b", "e", "v", {{"x", "h", "quoted\"uri\n", ltx2_asset_role::reference_image, -1, -1}}};
        std::string error;
        check(s.create(m.assets[0], m, "data", error), "create failed");
        check(!s.create(m.assets[0], m, "replacement", error), "duplicate accepted");
        ltx2_asset_store reopened(d);
        check(reopened.payload("x") == std::optional<std::string>("data"), "payload lost");
        check(nlohmann::json::parse(*reopened.metadata("x"))["uri"] == m.assets[0].uri, "JSON escaping lost");
        const auto outside = d / "outside";
        std::filesystem::create_directory(outside);
        std::ofstream(outside / "metadata.json") << "{}";
        std::ofstream(outside / "payload") << "keep";
        const auto root = d / "training/ltx2/assets";
        std::filesystem::create_directory_symlink(outside, root / "linked");
        for (const auto & id : {std::string(""), std::string(".."), std::string("../../.."), outside.string(), std::string("linked"), std::string("x\0suffix", 8)}) {
            check(!s.exists(id), "unsafe exists accepted");
            check(!s.metadata(id), "unsafe metadata accepted");
            check(!s.payload(id), "unsafe payload accepted");
            check(!s.remove(id), "unsafe deletion accepted");
        }
        check(std::filesystem::exists(outside / "payload"), "outside data removed");
        std::filesystem::remove(root / "x/payload");
        std::filesystem::create_symlink(outside / "payload", root / "x/payload");
        check(!s.payload("x"), "payload symlink followed");
        check(!s.remove("x"), "corrupt asset deleted");
        std::filesystem::remove(root / "x/payload");
        std::ofstream(root / "x/payload") << "data";
        check(s.remove("x"), "valid deletion failed");
        check(!s.exists("x"), "deleted asset exists");
        std::filesystem::remove_all(d);
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        std::filesystem::remove_all(d);
        return 1;
    }
}
