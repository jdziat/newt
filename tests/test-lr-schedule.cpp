// The step-level learning-rate schedule (src/llama-lr-sched.h) and lr_opt::get_lr_at (common): warmup and cosine values are exact, the warmup never reaches zero,
// the cosine stays at its floor after the last step, and lr_opt agrees with the pure function for every step.
#include "common.h"
#include "llama-lr-sched.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

static int g_fail = 0;
#define EXPECT_NEAR(got, want, tol, what) do { const double g_ = (got), w_ = (want); if (!(std::fabs(g_ - w_) <= (tol) * std::fabs(w_))) { \
    printf("  FAIL: %s: got %.9g want %.9g\n", what, g_, w_); g_fail++; } } while (0)

int main() {
    // warmup: step s runs at lr * (s + 1) / W
    for (int s = 0; s < 4; ++s) EXPECT_NEAR(llama_lr_at_step(1e-3f, -1.0f, s, 4, 0, false), 1e-3 * (s + 1) / 4.0, 1e-6, "warmup step");
    EXPECT_NEAR(llama_lr_at_step(1e-3f, -1.0f, 4, 4, 0, false), 1e-3, 1e-7, "first step after the warmup is the full rate");
    EXPECT_NEAR(llama_lr_at_step(1e-3f, -1.0f, 1000, 4, 0, false), 1e-3, 1e-7, "constant after the warmup");
    EXPECT_NEAR(llama_lr_at_step(2e-4f, -1.0f, 7, 0, 0, false), 2e-4, 1e-7, "no warmup, no cosine = constant");

    // cosine from the peak (after 2 warmup steps) to lr_min over steps 2..11 (total 12): exact endpoints and the midpoint
    const float peak = 1e-3f, floor_ = 1e-4f;
    EXPECT_NEAR(llama_lr_at_step(peak, floor_, 2, 2, 12, true), peak, 1e-6, "cosine starts at the peak");
    EXPECT_NEAR(llama_lr_at_step(peak, floor_, 7, 2, 12, true), 0.5 * (peak + floor_), 1e-6, "cosine midpoint");
    EXPECT_NEAR(llama_lr_at_step(peak, floor_, 11, 2, 12, true), floor_ + 0.5 * (peak - floor_) * (1.0 + std::cos(M_PI * 9.0 / 10.0)), 1e-5, "cosine last step");
    EXPECT_NEAR(llama_lr_at_step(peak, floor_, 12, 2, 12, true), floor_, 1e-7, "at total the floor");
    EXPECT_NEAR(llama_lr_at_step(peak, floor_, 500, 2, 12, true), floor_, 1e-7, "past total the floor, not the peak again");
    EXPECT_NEAR(llama_lr_at_step(peak, -1.0f, 12, 2, 12, true), 0.1 * peak, 1e-6, "no lr_min: the floor is a tenth of the peak");
    for (int s = 2; s < 12; ++s) {   // monotone non-increasing
        if (llama_lr_at_step(peak, floor_, s + 1, 2, 12, true) > llama_lr_at_step(peak, floor_, s, 2, 12, true)) { printf("  FAIL: cosine rises at step %d\n", s); g_fail++; }
    }

    // lr_opt (what llama-finetune uses) is the same function of its own fields
    lr_opt lr;
    lr.lr0 = 1e-3f; lr.lr_min = 1e-4f; lr.epochs = 3; lr.init();
    lr.warmup_steps = 2; lr.total_steps = 12; lr.use_cosine = true;
    for (int s = 0; s < 14; ++s) {
        EXPECT_NEAR(lr.get_lr_at(s, 0), llama_lr_at_step(lr.lr0, lr.lr_min, s, 2, 12, true), 1e-7, "lr_opt cosine == pure function");
    }
    // without cosine the epoch-level exponential decay still applies under the warmup
    lr_opt ex; ex.lr0 = 1e-3f; ex.lr_min = 1.25e-4f; ex.epochs = 3; ex.decay_epochs = 3; ex.init();   // three halvings over three epochs
    ex.warmup_steps = 4;
    EXPECT_NEAR(ex.get_lr_at(0, 0), 1e-3 / 4.0, 1e-6, "warmup scales the epoch-level rate (epoch 0)");
    EXPECT_NEAR(ex.get_lr_at(10, 1), 1e-3 * 0.5, 1e-5, "exponential decay after one epoch");
    EXPECT_NEAR(ex.get_lr_at(1, 2), 0.25e-3 * 2.0 / 4.0, 1e-5, "warmup step 1 on epoch 2's rate");

    printf("%s\n", g_fail == 0 ? "ALL PASS" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
