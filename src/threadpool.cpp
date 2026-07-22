#include "engine/threadpool.h"

#include <algorithm>

namespace engine {

ThreadPool::ThreadPool(unsigned n_threads) {
    if (n_threads < 1) n_threads = 1;
    n_units_ = n_threads;
    // workers_ = n_threads - 1; the calling thread is the last unit.
    for (unsigned i = 0; i + 1 < n_threads; ++i)
        workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (std::thread& t : workers_)
        if (t.joinable()) t.join();  // no orphans (Section 23)
}

void ThreadPool::run_chunks() {
    int c;
    while ((c = next_chunk_.fetch_add(1)) < nchunks_) {
        const int64_t begin = c * n_ / nchunks_;
        const int64_t end = (c + 1) * n_ / nchunks_;
        (*body_)(begin, end);
        if (completed_.fetch_add(1) + 1 == nchunks_) {
            std::lock_guard<std::mutex> lk(mtx_);
            cv_done_.notify_one();
        }
    }
}

void ThreadPool::worker_loop() {
    uint64_t last_seen = 0;
    for (;;) {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_work_.wait(lk, [&] { return stop_ || job_seq_ != last_seen; });
        if (stop_) return;
        last_seen = job_seq_;
        lk.unlock();
        run_chunks();
    }
}

void ThreadPool::parallel_for(
    int64_t n, const std::function<void(int64_t, int64_t)>& body) {
    if (n <= 0) return;

    // Serial fast path (single unit or trivially small work).
    if (n_units_ == 1) {
        body(0, n);
        return;
    }

    const int nchunks = static_cast<int>(std::min<int64_t>(n_units_, n));
    {
        std::lock_guard<std::mutex> lk(mtx_);
        body_ = &body;
        n_ = n;
        nchunks_ = nchunks;
        next_chunk_.store(0);
        completed_.store(0);
        ++job_seq_;
    }
    cv_work_.notify_all();

    run_chunks();  // caller participates

    std::unique_lock<std::mutex> lk(mtx_);
    cv_done_.wait(lk, [&] { return completed_.load() == nchunks_; });
    body_ = nullptr;
}

}  // namespace engine
