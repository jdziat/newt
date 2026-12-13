#pragma once

#include <atomic>
#include <mutex>

// Keep a generation request's cancellation flag alive across model loading.
// Admission is separate from the model mutex: cancellation must never wait for
// a multi-GB load, and a competing generation must not reset this flag.
class diffusion_generation_admission {
    std::unique_lock<std::mutex> lock;
    bool accepted = false;
    std::atomic<bool> & preparing;
public:
    diffusion_generation_admission(std::mutex & admission_mutex,
                                   const std::atomic<bool> & generating,
                                   std::atomic<bool> & cancelled,
                                   std::atomic<bool> & preparing_request)
        : lock(admission_mutex, std::try_to_lock), preparing(preparing_request) {
        if (lock.owns_lock() && !generating.load()) {
            cancelled.store(false); // Clear only the PREVIOUS request's cancellation.
            preparing.store(true);
            accepted = true;
        }
    }
    ~diffusion_generation_admission() { if (accepted) preparing.store(false); }
    void preparation_complete() { if (accepted) preparing.store(false); }
    explicit operator bool() const { return accepted; }
};
