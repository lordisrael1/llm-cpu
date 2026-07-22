// Minimal benchmark timer (Phase 0). Never optimize blind (Section 12).
#pragma once

#include <chrono>

namespace engine {

class Timer {
public:
    Timer() : start_(clock::now()) {}
    void reset() { start_ = clock::now(); }

    // Elapsed wall time in seconds.
    double seconds() const {
        return std::chrono::duration<double>(clock::now() - start_).count();
    }
    double millis() const { return seconds() * 1000.0; }

private:
    using clock = std::chrono::steady_clock;
    clock::time_point start_;
};

}  // namespace engine
