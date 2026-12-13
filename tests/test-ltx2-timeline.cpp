#include "../tools/server/ltx2-timeline.h"
#include <iostream>
#include <limits>
#include <stdexcept>

static void check(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}
int main() {
    try {
        auto result = ltx2_validate_timeline({{1.0, -1, -1}}, 25, 24.0, 8);
        check(result.ok && result.points[0].resolved_frame == 24 &&
              result.points[0].latent_frame == 3 && result.points[0].effective_frame == 17, "timestamp snapping");
        check(!ltx2_validate_timeline({{-1, 25, -1}}, 25, 24).ok, "out of bounds");
        check(!ltx2_validate_timeline({{-1, 1, -1}, {-1, 8, -1}}, 25, 24, 8).ok, "latent collision");
        check(!ltx2_validate_timeline({{0, 1, -1}}, 25, 24).ok, "ambiguous position");
        check(!ltx2_validate_timeline({{}}, 25, 24).ok, "missing position");
        for (double value : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::max()}) {
            check(!ltx2_validate_timeline({{value, -1, -1}}, 25, 24).ok, "unsafe timestamp");
        }
        check(!ltx2_validate_timeline({}, 25, std::numeric_limits<double>::infinity()).ok, "invalid fps");
        result = ltx2_validate_timeline({{-1, 17, -1}, {-1, 0, -1}, {-1, 8, -1}}, 25, 24, 8);
        check(result.ok && result.points[0].resolved_frame == 17 && result.points[1].resolved_frame == 0 &&
              result.points[2].effective_frame == 1, "input association/order lost");
        check(ltx2_validate_timeline({{-1, 1, -1}, {-1, 2, -1}}, 25, 24, 1).ok, "uncompressed frames");
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n'; return 1;
    }
}
