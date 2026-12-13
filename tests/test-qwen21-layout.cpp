#include "../src/llama-qwen21-layout.h"
#undef NDEBUG
#include <cassert>

int main() {
    llama_qwen21_layout l;
    // Text-only parity: advancing diagonal text, centered target grid.
    assert(llama_qwen21_make_layout({-1, -1}, {}, {2, 2}, l));
    assert(l.prefix_len == 2 && l.frame[2] == 2 && l.height[2] == -1);
    assert(!l.allows(0, 1) && !l.allows(1, 2) && l.allows(2, 5));
    // Two adjacent reference blocks remain distinct despite no intervening text.
    assert(llama_qwen21_make_layout({-1, 0, 1, -1}, {{2,2},{2,2}}, {2,4}, l));
    assert(l.prefix_len == 10 && l.image_ids.size() == 18);
    assert(l.source_rows == std::vector<int32_t>({0,4,5,6,7,8,9,10,11,3}));
    assert(l.allows(1,4) && !l.allows(1,5) && l.allows(5,1));
    assert(l.frame[1] == 1 && l.frame[5] == 3 && l.frame[9] == 5 && l.frame[10] == 6);
    assert(l.allows(10,17) && !l.allows(9,10));
    assert(!llama_qwen21_make_layout({0,0}, {{2,2}}, {2,2}, l));
    assert(!llama_qwen21_make_layout({1,0}, {{2,2},{2,2}}, {2,2}, l));
    assert(!llama_qwen21_make_layout({-1,0}, {}, {2,2}, l));
    // Rectangular reference and independently shaped target.
    assert(llama_qwen21_make_layout({-1,0,0,-1}, {{2,4}}, {4,2}, l));
    assert(l.prefix_len == 10 && l.height[1] == -1 && l.width[1] == -2);
    assert(l.frame[10] == 6 && l.height[10] == -2 && l.width[10] == -1);
    for (size_t q = 0; q < l.image_ids.size(); ++q) {
        for (size_t k = 0; k < l.image_ids.size(); ++k) {
            const bool reference_block = q >= 1 && q < 9 && k >= 1 && k < 9;
            const bool target_block = q >= 10 && k >= 10;
            assert(l.allows(q,k) == (q >= k || reference_block || target_block));
        }
    }
}
