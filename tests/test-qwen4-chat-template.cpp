// Qwen4-35B-A3B chat template (models/templates/Qwen-Qwen4-35B-A3B.jinja) rendered by the repo's own jinja engine must equal, byte for byte,
// what the python jinja2 library renders for the same variables. The 20 conversations are tests/fixtures/qwen4-chat/cases.json; the
// expected strings <name>.txt are written by tests/qwen4exp/gen_qwen4_chat_golden.py with jinja2 (tests/test_qwen4_chat_golden.py checks
// they are still what jinja2 produces). Run from the repository root (the test's WORKING_DIRECTORY).
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include <nlohmann/json.hpp>

#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/utils.h"

using json = nlohmann::ordered_json;

static std::string slurp(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open " + path);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::string render(const std::string & tmpl, const json & vars) {
    jinja::lexer lexer;
    auto lexer_res = lexer.tokenize(tmpl);
    jinja::program ast = jinja::parse_from_tokens(lexer_res);
    jinja::context ctx(tmpl);
    jinja::global_from_json(ctx, vars, true);
    jinja::runtime runtime(ctx);
    const jinja::value results = runtime.execute(ast);
    return runtime.gather_string_parts(results)->as_string().str();
}

int main() {
    const std::string dir = "tests/fixtures/qwen4-chat/";
    const std::string tmpl = slurp("models/templates/Qwen-Qwen4-35B-A3B.jinja");
    const json cases = json::parse(slurp(dir + "cases.json"));
    int failures = 0;
    for (const auto & c : cases) {
        const std::string name = c["name"];
        const std::string want = slurp(dir + name + ".txt");
        std::string got;
        try {
            got = render(tmpl, c["vars"]);
        } catch (const std::exception & e) {
            std::cout << "FAIL " << name << ": engine threw: " << e.what() << "\n";
            failures++;
            continue;
        }
        if (got != want) {
            failures++;
            size_t i = 0;
            while (i < got.size() && i < want.size() && got[i] == want[i]) {
                i++;
            }
            std::cout << "FAIL " << name << ": first difference at byte " << i << "\n  jinja2: " << json(want.substr(i, 80)).dump()
                      << "\n  engine: " << json(got.substr(i, 80)).dump() << "\n";
        } else {
            std::cout << "ok   " << name << " (" << got.size() << " bytes)\n";
        }
    }
    std::cout << (failures ? "FAILED" : "PASSED") << ": " << cases.size() - failures << "/" << cases.size() << "\n";
    return failures ? 1 : 0;
}
