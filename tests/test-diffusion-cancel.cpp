#include "../tools/server/server-diffusion-cancel.h"
#include <condition_variable>
#include <future>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed: %s\n", #x); std::abort(); } } while (0)

int main() {
    std::mutex admission_mutex;
    std::atomic<bool> generating{false}, cancelled{true}, preparing{false};
    std::atomic<int> samples{0};
    std::promise<void> load_started, finish_load;
    auto may_finish_load = finish_load.get_future();
    auto request = std::async(std::launch::async, [&] {
        diffusion_generation_admission admission(admission_mutex, generating, cancelled, preparing);
        CHECK(admission);
        CHECK(!cancelled.load()); // An idle previous Stop cannot poison this request.
        CHECK(preparing.load());
        load_started.set_value();
        may_finish_load.wait(); // Noninterruptible model loader.
        if (!cancelled.load()) ++samples;
    });
    load_started.get_future().wait();
    cancelled.store(true); // Stop while the model loader is blocked.
    {
        diffusion_generation_admission competing_edit(admission_mutex, generating, cancelled, preparing);
        CHECK(!competing_edit);
        CHECK(preparing.load());
        CHECK(cancelled.load()); // A competing request must not erase Stop.
    }
    finish_load.set_value();
    request.get();
    CHECK(samples.load() == 0);
    CHECK(!preparing.load());
    {
        diffusion_generation_admission next(admission_mutex, generating, cancelled, preparing);
        CHECK(next);
        CHECK(!cancelled.load());
        if (!cancelled.load()) ++samples;
        generating.store(true);
        next.preparation_complete();
        CHECK(!preparing.load());
        CHECK(generating.load()); // Status stays busy when preparation hands off to sampling.
    }
    CHECK(samples.load() == 1);
    CHECK(!preparing.load());
    generating.store(true);
    cancelled.store(true);
    {
        diffusion_generation_admission busy(admission_mutex, generating, cancelled, preparing);
        CHECK(!busy);
        CHECK(cancelled.load());
    }
    std::puts("cancel during load, competing admission, and next-request recovery passed");
}
