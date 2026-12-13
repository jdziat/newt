#include "llama-ltx2-geometry.h"
#include <cassert>
#include <cstdio>

int main() {
    int w = 768, h = 512;
    assert(llama_ltx2_geometry_override(nullptr, nullptr, w, h));
    assert(w == 768 && h == 512);
    assert(llama_ltx2_geometry_override("1024", "576", w, h));
    assert(w == 1024 && h == 576);
    const char * bad[][2] = {
        {"1024", nullptr}, {nullptr, "576"}, {"", "576"}, {"1024", ""},
        {"", ""}, {"-32", "576"}, {"+1024", "576"}, {" 1024", "576"},
        {"1024 ", "576"}, {"1024px", "576"}, {"0", "576"}, {"1024", "0"},
        {"4097", "576"}, {"99999999999999999999999999999", "576"},
        {"1024", "99999999999999999999999999999"}, {"1023", "576"}, {"1024", "575"}
    };
    for (const auto & pair : bad) {
        w = 768; h = 512;
        assert(!llama_ltx2_geometry_override(pair[0], pair[1], w, h));
        assert(w == 768 && h == 512);
    }
    assert(llama_ltx2_geometry_override("4096", "4096", w, h));
    assert(w == 4096 && h == 4096);
    assert(llama_ltx2_geometry_matches_vae(1024, 576, 32));
    assert(llama_ltx2_geometry_matches_vae(768, 512, 32));
    assert(!llama_ltx2_geometry_matches_vae(1024, 576, 128));
    assert(!llama_ltx2_geometry_matches_vae(1024, 576, 0));
    assert(!llama_ltx2_geometry_matches_vae(1024, 576, -32));
    assert(!llama_ltx2_geometry_matches_vae(1023, 576, 32));
    puts("PASS: unset/defaults, 16:9, 17 invalid pairs, limits, atomic failure, actual-VAE validation");
}
