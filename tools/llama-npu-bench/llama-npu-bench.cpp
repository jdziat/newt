// llama-npu-bench: NPU INT8 matmul microbenchmark at DiT-relevant dimensions
//
// Uses the same XclbinBuilder pipeline as ggml-npu (8-column NativeMatmulKernel).
// Reuses a single XrtRunner across benchmarks to avoid hw_context exhaustion.
//
// Usage:
//   llama-npu-bench [--all] [--json] [--warmup N] [--iters N] [--dims MxKxN]
//
// Requires: GGML_NPU_ENABLE=1 environment variable for hardware execution

#include <npu_tile_gen/codegen/xclbin_builder.hpp>
#include <npu_tile_gen/xclbin/xrt_runner.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

struct bench_dim {
    const char * label;
    size_t M, K, N;
    int    n_cols;  // 0 = use default (8)
};

// Dimensions that match available NativeMatmulKernel ELFs (tile=64x64):
//   K>=4096, N=1024, 8-col (K-patchable, K%512==0)
//   K>=4096, N=4096, 8-col (K-patchable, K%512==0)
//   K=2048,  N=1024, 8-col (exact)
//   K=512,   N=512,  4-col (exact)
static const bench_dim DIT_DIMS[] = {
    // Small M (256 = DiT 256x256 image, ~64 patches)
    {"M256 K4096 N1024",        256,  4096,  1024, 0},
    {"M256 K4096 N4096",        256,  4096,  4096, 0},
    {"M256 K8192 N1024",        256,  8192,  1024, 0},
    {"M256 K8192 N4096",        256,  8192,  4096, 0},
    {"M256 K2048 N1024",        256,  2048,  1024, 0},
    {"M256 K512 N512 4c",       256,   512,   512, 4},

    // Medium M (512, 1024 = DiT 512x512, ~256-1024 patches)
    {"M512 K4096 N1024",        512,  4096,  1024, 0},
    {"M512 K4096 N4096",        512,  4096,  4096, 0},
    {"M1024 K4096 N1024",      1024,  4096,  1024, 0},
    {"M1024 K4096 N4096",      1024,  4096,  4096, 0},
    {"M1024 K2048 N1024",      1024,  2048,  1024, 0},

    // Large M (2048, 4096 = DiT 768x768-1024x1024)
    {"M2048 K4096 N1024",      2048,  4096,  1024, 0},
    {"M2048 K4096 N4096",      2048,  4096,  4096, 0},
    {"M4096 K4096 N1024",      4096,  4096,  1024, 0},
    {"M4096 K4096 N4096",      4096,  4096,  4096, 0},

    // Large K (DiT MLP fc2-like: wide input, narrow output)
    {"M256 K12288 N1024",       256, 12288,  1024, 0},
    {"M256 K12288 N4096",       256, 12288,  4096, 0},
    {"M1024 K12288 N4096",     1024, 12288,  4096, 0},
};

static const int N_DIT_DIMS = sizeof(DIT_DIMS) / sizeof(DIT_DIMS[0]);

struct bench_result {
    double avg_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double stddev_ms = 0.0;
    double tops = 0.0;
    int    iterations = 0;
};

struct options {
    bool run_all    = false;
    bool json       = false;
    int  warmup     = 5;
    int  iters      = 20;
    int  tile_size  = 64;  // Tile size (64 default, matches available ELFs)
    int  n_cols     = 8;   // Number of AIE columns
    // Custom single dimension
    size_t custom_m = 0;
    size_t custom_k = 0;
    size_t custom_n = 0;
};

static void print_usage(const char * prog) {
    fprintf(stderr, "Usage: %s [options]\n", prog);
    fprintf(stderr, "\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  --all           Run all benchmark dimensions\n");
    fprintf(stderr, "  --json          Output results as JSON\n");
    fprintf(stderr, "  --warmup N      Warmup iterations (default: 5)\n");
    fprintf(stderr, "  --iters N       Benchmark iterations (default: 20)\n");
    fprintf(stderr, "  --dims MxKxN    Run a single custom dimension (e.g. 256x4096x1024)\n");
    fprintf(stderr, "  --tile N        Tile size: 64 (default) or 32\n");
    fprintf(stderr, "  --cols N        AIE columns: 4 or 8 (default)\n");
    fprintf(stderr, "  --help          Show this help\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Available ELF configs (tile=64): K>=4096/N=1024/8c, K>=4096/N=4096/8c,\n");
    fprintf(stderr, "  K=2048/N=1024/8c, K=512/N=512/4c\n");
}

static bool parse_dims(const char * s, size_t & m, size_t & k, size_t & n) {
    return sscanf(s, "%zux%zux%zu", &m, &k, &n) == 3;
}

// Supported M values (must match NPU M tables in ggml-npu.cpp)
static constexpr int64_t NPU_M_VALUES_32[] = {128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096};
static constexpr int64_t NPU_M_VALUES_64[] = {256, 512, 768, 1024, 1536, 2048, 3072, 4096};

static int64_t get_padded_m(int64_t actual_m, int tile_size) {
    if (tile_size == 64) {
        for (int64_t m : NPU_M_VALUES_64) {
            if (actual_m <= m) return m;
        }
    } else {
        for (int64_t m : NPU_M_VALUES_32) {
            if (actual_m <= m) return m;
        }
    }
    return 0;
}

// Run a single benchmark. Runner is created fresh for each call to avoid
// hw_context accumulation that causes segfaults when running many benchmarks.
static bool run_bench(const bench_dim & d, const options & opts, bench_result & result) {
    int64_t padded_m = get_padded_m(d.M, opts.tile_size);
    if (padded_m == 0) {
        fprintf(stderr, "M=%zu too large for padding table\n", d.M);
        return false;
    }

    int n_cols = (d.n_cols > 0) ? d.n_cols : opts.n_cols;

    // Step 1: Build XCLBIN using XclbinBuilder (same path as ggml-npu)
    npu_tile_gen::codegen::XclbinBuilder builder;
    npu_tile_gen::codegen::XclbinBuildConfig build_config;
    build_config.M = static_cast<int>(padded_m);
    build_config.K = static_cast<int>(d.K);
    build_config.N = static_cast<int>(d.N);
    build_config.m = opts.tile_size;
    build_config.k = opts.tile_size;
    build_config.n = opts.tile_size;
    build_config.n_aie_cols = n_cols;

    auto build_result = builder.build(build_config);
    if (!build_result) {
        fprintf(stderr, "XCLBIN build failed: %s\n", build_result.error().c_str());
        return false;
    }

    // Step 2: Save XCLBIN to temp file
    namespace fs = std::filesystem;
    std::string cache_dir = "/tmp/llama-npu-bench";
    fs::create_directories(cache_dir);
    std::string key = std::to_string(padded_m) + "x" + std::to_string(d.K) + "x" + std::to_string(d.N);
    std::string xclbin_path = cache_dir + "/bench_" + key + ".xclbin";

    {
        std::ofstream out(xclbin_path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(build_result->xclbin.data()), build_result->xclbin.size());
    }

    // Step 3: Init XRT runner (fresh for each benchmark to avoid hw_context leak)
    npu_tile_gen::xclbin::XrtRunner runner;
    auto init_r = runner.init(0);
    if (!init_r) {
        fprintf(stderr, "XRT init failed: %s\n", init_r.error().message.c_str());
        return false;
    }
    auto load_r = runner.load_xclbin(xclbin_path);
    if (!load_r) {
        fprintf(stderr, "XCLBIN load failed: %s\n", load_r.error().message.c_str());
        return false;
    }

    // Step 4: Prepare buffers (same layout as ggml-npu: separate A, B, C)
    const size_t a_bytes = padded_m * d.K * sizeof(int8_t);
    const size_t b_bytes = d.N * d.K * sizeof(int8_t);
    const size_t c_bytes = padded_m * d.N * sizeof(int32_t);

    std::vector<uint8_t> a_buf(a_bytes, 1);  // INT8 activations
    std::vector<uint8_t> b_buf(b_bytes, 1);  // INT8 weights
    std::vector<uint8_t> c_buf(c_bytes, 0);  // INT32 output

    npu_tile_gen::xclbin::RunConfig run_config{};
    run_config.instructions = build_result->npu_instructions;
    run_config.input2_arg = 4;
    run_config.output_arg = 5;
    run_config.timeout_ms = 30000;  // 30s timeout for large matrices

    // Step 5: Warmup
    for (int i = 0; i < opts.warmup; i++) {
        auto r = runner.run(
            std::span<const uint8_t>(a_buf),
            std::span<const uint8_t>(b_buf),
            std::span<uint8_t>(c_buf),
            run_config);
        if (!r) {
            fprintf(stderr, "Warmup run failed: %s\n", r.error().message.c_str());
            return false;
        }
        // After first run, weights are persistent
        run_config.input2_persistent = true;
    }

    // Step 6: Benchmark
    std::vector<double> timings;
    for (int i = 0; i < opts.iters; i++) {
        auto start = std::chrono::high_resolution_clock::now();
        auto r = runner.run(
            std::span<const uint8_t>(a_buf),
            std::span<const uint8_t>(b_buf),
            std::span<uint8_t>(c_buf),
            run_config);
        auto end = std::chrono::high_resolution_clock::now();

        if (!r) {
            fprintf(stderr, "Bench run %d failed: %s\n", i, r.error().message.c_str());
            return false;
        }

        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        timings.push_back(ms);
    }

    // Calculate statistics
    double sum = std::accumulate(timings.begin(), timings.end(), 0.0);
    double avg = sum / timings.size();
    double min_val = *std::min_element(timings.begin(), timings.end());
    double max_val = *std::max_element(timings.begin(), timings.end());

    double sq_sum = 0.0;
    for (double t : timings) { sq_sum += (t - avg) * (t - avg); }
    double stddev = std::sqrt(sq_sum / timings.size());

    // Calculate TOPS (using actual M, not padded)
    size_t total_ops = d.M * d.K * d.N * 2;  // multiply-add = 2 ops
    double tops = (double)total_ops / (avg * 1e-3) / 1e12;

    result.avg_ms = avg;
    result.min_ms = min_val;
    result.max_ms = max_val;
    result.stddev_ms = stddev;
    result.tops = tops;
    result.iterations = opts.iters;
    return true;
}

int main(int argc, char ** argv) {
    options opts;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--all") == 0) {
            opts.run_all = true;
        } else if (strcmp(argv[i], "--json") == 0) {
            opts.json = true;
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            opts.warmup = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            opts.iters = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--dims") == 0 && i + 1 < argc) {
            if (!parse_dims(argv[++i], opts.custom_m, opts.custom_k, opts.custom_n)) {
                fprintf(stderr, "error: invalid dimension format '%s' (expected MxKxN)\n", argv[i]);
                return 1;
            }
        } else if (strcmp(argv[i], "--tile") == 0 && i + 1 < argc) {
            opts.tile_size = atoi(argv[++i]);
            if (opts.tile_size != 32 && opts.tile_size != 64) {
                fprintf(stderr, "error: tile size must be 32 or 64\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--cols") == 0 && i + 1 < argc) {
            opts.n_cols = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "error: unknown option '%s'\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!opts.run_all && opts.custom_m == 0) {
        fprintf(stderr, "error: specify --all or --dims MxKxN\n\n");
        print_usage(argv[0]);
        return 1;
    }

    // Check hardware availability
    if (!npu_tile_gen::xclbin::is_xrt_available()) {
        fprintf(stderr, "warning: XRT not available, benchmarks will fail\n");
    } else {
        int n_devices = npu_tile_gen::xclbin::get_xrt_device_count();
        fprintf(stderr, "NPU devices found: %d\n", n_devices);
    }

    // Build dimension list
    std::vector<bench_dim> dims;
    if (opts.custom_m > 0) {
        dims.push_back({"custom", opts.custom_m, opts.custom_k, opts.custom_n, 0});
    }
    if (opts.run_all) {
        for (int i = 0; i < N_DIT_DIMS; i++) {
            dims.push_back(DIT_DIMS[i]);
        }
    }

    fprintf(stderr, "Running %zu benchmarks (warmup=%d, iters=%d, tile=%d, cols=%d)\n\n",
            dims.size(), opts.warmup, opts.iters, opts.tile_size, opts.n_cols);

    if (opts.json) {
        fprintf(stdout, "[\n");
    } else {
        fprintf(stdout, "%-25s %6s %6s %6s | %8s %8s %8s | %7s\n",
                "Label", "M", "K", "N", "avg_ms", "min_ms", "max_ms", "TOPS");
        fprintf(stdout, "%-25s %6s %6s %6s | %8s %8s %8s | %7s\n",
                "-------------------------", "------", "------", "------",
                "--------", "--------", "--------", "-------");
    }

    int successes = 0;
    int failures  = 0;

    for (size_t i = 0; i < dims.size(); i++) {
        const auto & d = dims[i];

        fprintf(stderr, "  [%zu/%zu] %s (%zux%zux%zu)...",
                i + 1, dims.size(), d.label, d.M, d.K, d.N);
        fflush(stderr);

        // Fork a subprocess for each benchmark to ensure clean XRT hw_context
        // cleanup. The XRT driver segfaults after 2+ consecutive hw_context
        // creations in the same process.
        bench_result r;
        bool bench_ok = false;
        int pipefd[2];
        if (pipe(pipefd) == 0) {
            pid_t pid = fork();
            if (pid == 0) {
                // Child: run benchmark and write result to pipe
                close(pipefd[0]);
                bool ok = run_bench(d, opts, r);
                if (ok) {
                    uint8_t status = 1;
                    (void)write(pipefd[1], &status, 1);
                    (void)write(pipefd[1], &r, sizeof(r));
                } else {
                    uint8_t status = 0;
                    (void)write(pipefd[1], &status, 1);
                }
                close(pipefd[1]);
                _exit(ok ? 0 : 1);
            } else if (pid > 0) {
                // Parent: read result from pipe
                close(pipefd[1]);
                uint8_t status = 0;
                ssize_t n = read(pipefd[0], &status, 1);
                if (n == 1 && status == 1) {
                    n = read(pipefd[0], &r, sizeof(r));
                    bench_ok = (n == (ssize_t)sizeof(r));
                }
                close(pipefd[0]);
                int wstatus;
                waitpid(pid, &wstatus, 0);
                if (!WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0) {
                    bench_ok = false;
                }
            }
        }

        if (bench_ok) {
            if (opts.json) {
                fprintf(stdout, "  {\"label\": \"%s\", \"M\": %zu, \"K\": %zu, \"N\": %zu, "
                        "\"avg_ms\": %.6f, \"min_ms\": %.6f, \"max_ms\": %.6f, \"stddev_ms\": %.6f, "
                        "\"tops\": %.4f, \"iterations\": %d}%s\n",
                        d.label, d.M, d.K, d.N,
                        r.avg_ms, r.min_ms, r.max_ms, r.stddev_ms,
                        r.tops, r.iterations,
                        (i + 1 == dims.size()) ? "" : ",");
            } else {
                fprintf(stdout, "%-25s %6zu %6zu %6zu | %8.3f %8.3f %8.3f | %7.2f\n",
                        d.label, d.M, d.K, d.N, r.avg_ms, r.min_ms, r.max_ms, r.tops);
            }
            fprintf(stderr, " %.2f TOPS (%.3f ms avg)\n", r.tops, r.avg_ms);
            successes++;
        } else {
            fprintf(stderr, " FAILED\n");
            if (opts.json) {
                fprintf(stdout, "  {\"label\": \"%s\", \"M\": %zu, \"K\": %zu, \"N\": %zu, "
                        "\"error\": \"failed\"}%s\n",
                        d.label, d.M, d.K, d.N,
                        (i + 1 == dims.size()) ? "" : ",");
            }
            failures++;
        }
    }

    if (opts.json) {
        fprintf(stdout, "]\n");
    }

    fprintf(stderr, "\nDone: %d succeeded, %d failed\n", successes, failures);
    return failures > 0 ? 1 : 0;
}
