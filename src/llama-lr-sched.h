// The step-level learning-rate schedule shared by every LLM training path (llama-finetune single process / data parallel, and the tensor-parallel driver in
// llama-tp-train.cpp). A pure function of (step, the schedule): every rank that is given the same schedule computes the same rate for the same step, with no state.
//
//   lr_epoch  the rate the epoch-level schedule gives (lr0, or lr0 halving per epoch towards lr_min: lr_opt::get_lr). The step-level part is applied ON TOP of it.
//   warmup    linear: step s (0-based) < warmup runs at lr_epoch * (s + 1) / warmup, so the first step is never zero (the optimizers assert alpha > 0) and step warmup - 1
//             reaches lr_epoch.
//   cosine    after the warmup, half a cosine from lr_peak down to lr_floor over the remaining total_steps - warmup steps; lr_floor = lr_min if > 0, else 0.1 * lr_peak.
//             From step total_steps on the rate stays at lr_floor (it does NOT jump back to the peak). The epoch-level exponential decay is not combined with it: the caller
//             passes lr0 as lr_epoch when cosine is on.
#pragma once

#include <cmath>
#include <cstdint>

inline float llama_lr_at_step(float lr_epoch, float lr_min, int64_t step, int64_t warmup, int64_t total, bool cosine) {
    if (warmup > 0 && step < warmup) {
        return lr_epoch * (float) (step + 1) / (float) warmup;
    }
    if (cosine && total > warmup) {
        const float lr_floor = lr_min > 0.0f ? lr_min : lr_epoch * 0.1f;
        if (step >= total) {
            return lr_floor;
        }
        const float progress = (float) (step - warmup) / (float) (total - warmup);
        return lr_floor + 0.5f * (lr_epoch - lr_floor) * (1.0f + std::cos(3.14159265358979323846f * progress));
    }
    return lr_epoch;
}
