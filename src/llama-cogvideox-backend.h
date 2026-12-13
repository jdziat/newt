#pragma once

// CogVideoX BACKEND SELECTION -- shared by the DiT (llama-video-diffusion.cpp)
// and the VAE (llama-cogvideox-vae.cpp), which are separate translation
// units that were BOTH hardcoding
//
//     ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)
//
// through round 4. Round 4 measured what that costs: 120 s per denoise step at
// 480x320x25 on eight cores, which puts CogVideoX's own default geometry
// (720x480x49, 50 steps) at roughly twenty hours -- a wall-clock limit, not a
// correctness or an admission one.
//
// THREE THINGS THIS DELIBERATELY DOES, each of which is a wrong answer if left
// to a default:
//
// 1. THE CPU PATH GETS ALL THE CORES. `ggml_backend_init_by_type(CPU)` leaves
//    the threadpool at GGML_DEFAULT_N_THREADS, which is 4. Round 4's 120 s/step
//    was four threads on eight cores, and the same binary on a 32-core host was
//    still four threads. So "CPU" was never even measuring the CPU. This is
//    fixed on the fallback path too, not only when no device is present.
//
// 2. THE DEVICE IS OPT-IN, BECAUSE PARITY WAS MEASURED AND IT FAILS.
//    `LLAMA_COGVIDEO_DEVICE=<ggml device name>` moves both models onto a
//    device; without it the CPU is used. That is not caution, it is a number:
//    round 5 ran the DiT golden on a device and the FIRST projection stage is
//    already out of bounds, on two different backends over the same hardware.
//
//      stage           CPU (bar 1e-3)   ROCm0      Vulkan0
//      text_proj         2.071e-04    6.647e-03   6.629e-03
//      output            6.024e-05    7.825e-03   7.564e-03
//      -> 106 checks, 0 failed        52 failed   52 failed
//
//      VAE conv_out      1.5e-05ish   2.767e-04 rel_rms / 8.870e-04 rel_peak
//      -> 76 checks, 0 failed         32 failed
//
//    `text_proj` is one matmul against an F16 weight applied to an F32 input,
//    and the device is 32x further from the F32 reference than the CPU is on
//    the same weights. That is an F16 ACCUMULATION difference in the backend's
//    mul_mat, not a bug in this file, and it is not something a tolerance
//    should be widened to accept: the golden bars were set at 2x the measured
//    worst for a reason (§6). The device also cannot satisfy the VAE's
//    budget-sweep bit-identity check at all -- different im2col piece heights
//    give different kernel tilings and therefore different rounding, so that
//    test is a CPU-only property by construction.
//
//    The path is kept, wired and fast (measured below) so that whoever fixes
//    the precision has nothing left to build; it is simply not the default.
//    If the picked device cannot hold the weights the loader still retries on
//    the CPU rather than refusing, because a slow render is a render.
//
//    Measured, 480x320 / 25 frames, both CFG branches, same binary:
//      CPU,  4 threads (round 4, 8-core host)     120 s/step
//      CPU,  8 threads (8-core host)               66 s/step
//      CPU, 32 threads (32-core host)              70 s/step
//      Vulkan0, gfx1151                           4.1 s/step   <- 17x
//    So the speed is real and the correctness is not, today.
//
// 3. RPC IS NEVER PICKED IMPLICITLY. Reaching off-box because a plugin happened
//    to register is not something a render should do without being asked.
//
// The ranking (Vulkan > CUDA > ROCm/HIP > other) is transcribed from
// `ltx2_pick_device` rather than re-derived, so the two stacks agree about
// which device is "the" device on a host that exposes several.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

static inline int cogvideo_cpu_threads(void) {
    if (const char * e = getenv("LLAMA_COGVIDEO_THREADS")) {
        const int n = atoi(e);
        if (n > 0) return n;
    }
    const unsigned hc = std::thread::hardware_concurrency();
    return hc > 0 ? (int) hc : 4;
}

static inline ggml_backend_dev_t cogvideo_pick_device(void) {
    // NO ENV, NO DEVICE. See point 2 above: the device path is measured and it
    // is 32x further from the reference than the CPU on the very first matmul.
    const char * env = getenv("LLAMA_COGVIDEO_DEVICE");
    if (!env || !env[0]) return nullptr;
    if (!strcmp(env, "CPU") || !strcmp(env, "cpu") || !strcmp(env, "none")) {
        return nullptr;
    }
    if (strcmp(env, "auto") != 0) {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (!strcmp(ggml_backend_dev_name(d), env)) return d;
        }
        fprintf(stderr, "cogvideo: LLAMA_COGVIDEO_DEVICE=%s matches no ggml device; "
                        "falling back to automatic selection\n", env);
    }

    ggml_backend_dev_t best = nullptr;
    int best_rank = -1;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type ty = ggml_backend_dev_type(d);
        if (ty != GGML_BACKEND_DEVICE_TYPE_GPU && ty != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
        const std::string  nm  = reg ? ggml_backend_reg_name(reg) : "";
        if (nm == "RPC") continue;
        const int rank = (nm == "Vulkan") ? 3 : (nm == "CUDA") ? 2
                       : (nm == "ROCm" || nm == "HIP") ? 1 : 0;
        if (rank > best_rank) { best_rank = rank; best = d; }
    }
    return best;
}

static inline ggml_backend_t cogvideo_init_cpu_backend(void) {
    ggml_backend_t b = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (b) ggml_backend_cpu_set_n_threads(b, cogvideo_cpu_threads());
    return b;
}

// Returns a backend and, through `out_name`, what it actually got -- the
// caller prints it, because "which device did this render use" must be in the
// log of every render rather than inferred from its wall clock.
static inline ggml_backend_t cogvideo_init_backend(const char * who, std::string * out_name) {
    ggml_backend_dev_t dev = cogvideo_pick_device();
    if (dev) {
        ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
        if (b) {
            fprintf(stderr,
                    "%s: running on '%s' BY REQUEST. This path does NOT hold the golden "
                    "bars: round 5 measured the DiT's first projection at 6.6e-03 against "
                    "the reference where the CPU is at 2.1e-04, on both ROCm and Vulkan, "
                    "and 52 of 106 DiT checks and 32 of 76 VAE checks fail there. It is "
                    "~17x faster and it is not verified.\n",
                    who, ggml_backend_dev_name(dev));
            if (out_name) *out_name = ggml_backend_dev_name(dev);
            return b;
        }
        fprintf(stderr, "%s: device '%s' failed to initialise; using the CPU\n",
                who, ggml_backend_dev_name(dev));
    }
    ggml_backend_t b = cogvideo_init_cpu_backend();
    if (b && out_name) {
        char buf[64];
        snprintf(buf, sizeof(buf), "CPU (%d threads)", cogvideo_cpu_threads());
        *out_name = buf;
    }
    return b;
}
