#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>

// Rectified-flow Euler ancestral, pinned to ComfyUI b058ec652802e1de24f1d429b3c7c1fb868f791c,
// comfy/k_diffusion/sampling.py:sample_euler_ancestral_RF. These are flow times,
// not the sigma-space v-prediction convention used by the generic Euler-A.
struct llama_flow_ancestral_coefficients {
    double down;
    double rescale;
    double noise;
};

inline bool llama_flow_ancestral_coefficients_for(
        float t, float next, float eta, llama_flow_ancestral_coefficients & c) {
    if (!std::isfinite(t) || !std::isfinite(next) || !std::isfinite(eta) ||
        t <= 0 || t > 1 || next < 0 || next > t || eta < 0 || eta > 1) return false;
    // Millisecond-rounded Base schedules can repeat times, including t=1.
    // Their update is the identity; avoid the otherwise undefined 0/0 at t=1.
    if (next == t) {
        c = {t, 1.0, 0.0};
        return true;
    }
    const double s = next;
    const double d = s * (1.0 + (s / t - 1.0) * eta);
    const double q = (1.0 - s) / (1.0 - d);
    c = {d, q, std::sqrt(std::max(0.0, s*s - d*d*q*q))};
    return true;
}

// Domain-separated SplitMix64 finalizer: sharing a raw seed with initial
// mt19937_64 latent noise would reuse its Gaussian draws and break RF variance.
// The tag is ASCII "KREA2_EA". Eta is deliberately absent for matched comparisons.
inline uint64_t llama_flow_ancestral_seed(uint64_t seed) {
    uint64_t z = (seed ^ 0x4b524541325f4541ULL) + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// One instance per image: no global/scheduler RNG state, and seed zero is valid.
// A separate noise stream leaves the initial latent unchanged across samplers.
class llama_flow_ancestral {
public:
    llama_flow_ancestral(float eta, uint64_t seed) : eta_(eta), rng_(llama_flow_ancestral_seed(seed)) {}

    bool step(float * out, const float * x, const float * velocity, size_t n,
              float t, float next) {
        llama_flow_ancestral_coefficients c;
        if (!llama_flow_ancestral_coefficients_for(t, next, eta_, c)) return false;
        if (next == t) {
            for (size_t i = 0; i < n; ++i) out[i] = x[i];
            return true; // No velocity arithmetic or RNG consumption for zero dt.
        }
        if (eta_ == 0) {
            // Match flow_match_step's exact flow Euler update: x + (next - t) * v.
            const float delta = next - t;
            for (size_t i = 0; i < n; ++i) out[i] = x[i] + delta * velocity[i];
            return true;
        }
        for (size_t i = 0; i < n; ++i) {
            const float denoised = x[i] - t * velocity[i];
            // Final time zero never draws noise (and t=1 never divides by 1-t).
            if (next == 0) out[i] = denoised;
            else {
                const double r = c.down / t;
                out[i] = (float)(c.rescale * (r*x[i] + (1.0-r)*denoised) +
                                 c.noise * normal_(rng_));
            }
        }
        return true;
    }
private:
    float eta_;
    std::mt19937_64 rng_;
    std::normal_distribution<float> normal_{0.0f, 1.0f};
};
