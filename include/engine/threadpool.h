// Persistent thread pool (ADR-009). Built once; parallelizes a matmul by
// splitting OUTPUT ROWS across workers with a barrier per op (ADR-024).
//
// Race-freedom invariants (ADR-024), which every future change must preserve:
//   * Each parallel unit writes a DISJOINT, contiguous row range of the output.
//   * Shared inputs (W, x) are read-only during the op.
//   * The only synchronization is the per-op barrier below.
// Because a given output row is always computed entirely by one unit with the
// same accumulation order, results are bit-identical across thread counts
// (ADR-019) -- the continuous race detector.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace engine {

class ThreadPool {
public:
    explicit ThreadPool(unsigned n_threads);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Runs body over contiguous disjoint sub-ranges covering [0, n). The calling
    // thread participates. Returns after every sub-range has completed (barrier).
    void parallel_for(int64_t n,
                      const std::function<void(int64_t begin, int64_t end)>& body);

    // Total parallel units (workers + the calling thread).
    unsigned units() const { return n_units_; }

private:
    void worker_loop();
    void run_chunks();

    std::vector<std::thread> workers_;
    unsigned n_units_ = 1;

    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t job_seq_ = 0;

    // Current job (valid while a parallel_for is in flight).
    const std::function<void(int64_t, int64_t)>* body_ = nullptr;
    int64_t n_ = 0;
    int nchunks_ = 0;
    std::atomic<int> next_chunk_{0};
    std::atomic<int> completed_{0};
};

}  // namespace engine
