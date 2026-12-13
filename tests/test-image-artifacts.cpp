#include "../tools/server/server-image-artifacts.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <map>

namespace fs = std::filesystem;
using json = server_image_artifacts::json;
static void check(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
int main() {
    const auto root = fs::temp_directory_path() / ("llama-artifacts-test-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    const std::string id = "img-0123456789abcdefghijklmnopqrstuv";
    const std::string pending_id = "img-1123456789abcdefghijklmnopqrstuv";
    // PNG signature plus a small payload: storage does not decode pixels.
    const std::vector<uint8_t> png = {137,80,78,71,13,10,26,10,0,1,2,3};
    try {
        {
            server_image_artifacts store(root.string());
            auto row = store.begin(id, "model", 123, "prompt", "negative", {{"n",2}});
            check(row["retention"]["status"] == "pending", "begin failed");
            check(store.active_id() == id, "active ID missing");
            check(store.save_png(row, 0, png), "first image not saved");
            check(store.save_png(row, 1, png), "second image not saved");
            auto pending_collision = store.begin(id, "bad", 999, "bad", "", json::object());
            store.finish(pending_collision);
            check(store.get(id)["status"] == "pending", "collision finalized another generation");
            check(store.active_id() == id, "collision cleared another active generation");
            store.finish(row);
            check(row["retention"]["status"] == "retained", "retention not finalized");
            check(store.active_id().empty(), "active ID not cleared");
            std::string bytes;
            check(store.read_png(id, 1, bytes) && bytes.size() == png.size(), "second image unreadable");
            check(!store.read_png(id, 2, bytes), "missing artifact exposed");
            check(!store.read_png("../" + id, 0, bytes), "traversal accepted");
            check(!store.read_png(id, -1, bytes), "negative index accepted");
            check(store.get(id)["artifacts"][0]["url"] == "./v1/images/generations/" + id + "/artifacts/0", "URL contract changed");
            auto duplicate = store.begin(id, "overwrite", 999, "bad", "", json::object());
            store.finish(duplicate);
            check(store.get(id)["model"] == "model", "collision clobbered output");
            server_image_artifacts competing(root.string());
            auto rejected = competing.begin(pending_id, "x", 1, "", "", json::object());
            check(rejected["retention"]["status"] == "failed", "competing writer allowed");
            auto pending = store.begin(pending_id, "model", 124, "p", "", json::object());
            check(store.save_png(pending, 0, png), "pending artifact failed");
        }
        {
            server_image_artifacts restarted(root.string());
            std::string bytes;
            check(restarted.read_png(id, 0, bytes), "completed artifact lost after restart");
            check(restarted.get(pending_id)["status"] == "failed", "interrupted generation not reconciled");
            check(restarted.read_png(pending_id, 0, bytes), "partial output lost after restart");
            check(restarted.list().size() == 2, "history missing records");
            check(restarted.list(1).size() == 1 && restarted.list(1)[0]["id"] == pending_id, "bounded history lost newest row");
            check(!restarted.get(id).contains("_writable"), "internal state leaked into manifest");
            std::ofstream(root / id / "1.png", std::ios::binary | std::ios::trunc) << "bad";
            check(!restarted.read_png(id, 1, bytes), "truncated file served");
#ifndef _WIN32
            fs::remove(root / id / "0.png");
            fs::create_symlink(root / pending_id / "0.png", root / id / "0.png");
            check(!restarted.read_png(id, 0, bytes), "symlink artifact served");
#endif
        }
        {
            server_image_artifacts failure_store((root / "failure-cases").string());
            auto empty = failure_store.begin(id, "model", 125, "p", "", json::object());
            failure_store.finish(empty, "Sampling failed");
            check(empty["status"] == "failed", "sampling failure lost");
            check(empty["retention"]["status"] == "failed" && empty["artifacts"].empty(), "empty failure claims retained pixels");
            check(!empty["retention"]["error"].get<std::string>().empty(), "missing empty-retention reason");
            check(failure_store.get(id)["retention"]["status"] == "failed", "empty failure not persisted");
            auto partial = failure_store.begin(pending_id, "model", 126, "p", "", {{"n", 2}});
            check(failure_store.save_png(partial, 0, png), "partial image was not saved");
            failure_store.finish(partial, "Second image failed");
            check(partial["status"] == "failed" && partial["retention"]["status"] == "retained", "partial retained output mislabeled");
            std::string bytes;
            check(failure_store.read_png(pending_id, 0, bytes), "partial output unreadable after failure");
        }
        {
            std::map<std::string, json> records;
            std::map<std::pair<std::string, int>, std::string> blobs;
            server_image_artifacts::database_storage db {
                [&](const json & record) { records[record.at("id").get<std::string>()] = record; return true; },
                [&](const std::string & key) { return records.count(key) ? records.at(key) : json(nullptr); },
                [&](int) { std::vector<json> rows; for (const auto & row : records) rows.push_back(row.second); return rows; },
                [&](const std::string & key, int index, const std::string & data) { blobs[{key, index}] = data; return true; },
                [&](const std::string & key, int index, std::string & data) { auto it = blobs.find({key, index}); if (it == blobs.end()) return false; data = it->second; return true; }
            };
            {
                server_image_artifacts writer((root / "db-writer").string());
                writer.set_database(db);
                auto row = writer.begin(id, "model", 1000, "cross-browser", "", json::object());
                check(writer.save_png(row, 0, png), "database PNG save failed");
                writer.finish(row);
                check(records.at(id)["retention"]["status"] == "retained", "database record not completed");
            }
            server_image_artifacts reader((root / "empty-reader").string());
            reader.set_database(db);
            std::string bytes;
            check(reader.read_png(id, 0, bytes), "image unavailable without writer filesystem");
            check(bytes == std::string(png.begin(), png.end()), "database PNG bytes changed");
            check(reader.list().size() == 1, "database generation missing from history");
            check(reader.remove(id), "database-only image could not be deleted");
            check(!reader.read_png(id, 0, bytes), "deleted database image still served");
        }
        const auto blocker = root / "not-a-directory";
        std::ofstream(blocker) << "file";
        server_image_artifacts broken(blocker.string());
        auto failed = broken.begin(id, "m", 1, "p", "", json::object());
        check(!broken.save_png(failed, 0, png), "unwritable store accepted image");
        broken.finish(failed);
        check(failed["retention"]["status"] == "failed", "write failure not explicit");
        fs::remove_all(root);
        std::cout << "image artifact persistence tests passed\n";
        return 0;
    } catch (const std::exception & e) {
        fs::remove_all(root);
        std::cerr << e.what() << '\n';
        return 1;
    }
}
