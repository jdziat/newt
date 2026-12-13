#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

// Native Qwen-Image-2.1 joint sequence. VLM image slots are replaced by four
// VAE tokens; text rows stay in place. References precede the generated image.
// source_rows indexes [VLM text projection | reference image projection].
struct llama_qwen21_grid { int height; int width; };
struct llama_qwen21_layout {
    std::vector<int32_t> source_rows;
    std::vector<int32_t> image_ids;
    std::vector<float> frame, height, width;
    int64_t prefix_len = 0;

    bool allows(size_t query, size_t key) const {
        if (query >= image_ids.size() || key >= image_ids.size()) return false;
        return query >= key || (image_ids[query] >= 0 && image_ids[query] == image_ids[key]);
    }
};

// slot_ids contains -1 for text and the zero-based reference index for visual
// rows. Every image must occupy a contiguous run, in reference order.
inline bool llama_qwen21_make_layout(
    const std::vector<int32_t> & slot_ids,
    const std::vector<llama_qwen21_grid> & refs,
    llama_qwen21_grid target,
    llama_qwen21_layout & out
) {
    out = {};
    if (target.height <= 0 || target.width <= 0 || refs.size() > 10) return false;
    int position = 0;
    int32_t ref_row = (int32_t)slot_ids.size();
    size_t cursor = 0;
    auto text = [&](int32_t source) {
        out.source_rows.push_back(source);
        out.image_ids.push_back(-1);
        out.frame.push_back((float)position);
        out.height.push_back((float)position);
        out.width.push_back((float)position++);
    };
    auto grid = [&](llama_qwen21_grid g, int id, bool reference) {
        for (int h = 0; h < g.height; ++h) for (int w = 0; w < g.width; ++w) {
            if (reference) out.source_rows.push_back(ref_row++);
            out.image_ids.push_back(id);
            out.frame.push_back((float)position);
            out.height.push_back((float)(h - (g.height - g.height / 2)));
            out.width.push_back((float)(w - (g.width - g.width / 2)));
        }
        position += std::max(g.height, g.width);
    };
    for (size_t i = 0; i < refs.size(); ++i) {
        while (cursor < slot_ids.size() && slot_ids[cursor] == -1) {
            text((int32_t)cursor++);
        }
        size_t start = cursor;
        while (cursor < slot_ids.size() && slot_ids[cursor] == (int32_t)i) ++cursor;
        const auto g = refs[i];
        if (g.height <= 0 || g.width <= 0 || cursor == start ||
            (int64_t)(cursor - start) * 4 != (int64_t)g.height * g.width) {
            out = {};
            return false;
        }
        grid(g, (int)i, true);
    }
    while (cursor < slot_ids.size()) {
        if (slot_ids[cursor] != -1) { out = {}; return false; }
        text((int32_t)cursor++);
    }
    out.prefix_len = (int64_t)out.image_ids.size();
    grid(target, (int)refs.size(), false);
    return true;
}
