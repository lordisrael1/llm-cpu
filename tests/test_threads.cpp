#include "engine/generate.h"
#include "engine/model.h"
#include "engine/runtime.h"
#include "engine/sampler.h"
#include "engine/threadpool.h"
#include "test_framework.h"
#include "ref_data.h"

#include <atomic>
#include <numeric>
#include <string>
#include <vector>

using namespace engine;

#ifndef MODEL_DIR
#define MODEL_DIR "."
#endif

namespace {
Model load_model() {
    return std::move(load_lem(std::string(MODEL_DIR) + "/tiny.lem").value());
}

std::vector<int32_t> greedy_run(Model& m, unsigned threads, uint32_t n) {
    auto rt = Runtime::create(m, m.hp.max_seq, threads);
    SamplerConfig sc;
    sc.greedy = true;
    Sampler s(sc);
    return std::move(generate(rt.value(), s, {256, 72, 101, 108, 108, 111}, n)
                         .value()
                         .tokens);
}
}  // namespace

TEST(threads_determinism_1_vs_N) {
    // The race gate (ADR-024): 1-thread and N-thread output must be identical.
    Model m = load_model();
    auto t1 = greedy_run(m, 1, 24);
    auto t4 = greedy_run(m, 4, 24);
    auto t8 = greedy_run(m, 8, 24);
    CHECK(t1 == t4);
    CHECK(t1 == t8);
}

TEST(threads_match_reference) {
    // And the multithreaded path still equals the numpy reference.
    refdata::Reference ref;
    CHECK(refdata::load(std::string(MODEL_DIR) + "/reference.bin", ref));
    Model m = load_model();
    auto got = greedy_run(m, 4, static_cast<uint32_t>(ref.greedy.size()));
    CHECK(got == ref.greedy);
}

TEST(threadpool_parallel_for_covers_range) {
    // Every index visited exactly once across disjoint sub-ranges.
    ThreadPool pool(4);
    const int64_t n = 10000;
    std::vector<int> hits(n, 0);
    pool.parallel_for(n, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) hits[i]++;
    });
    for (int64_t i = 0; i < n; ++i) CHECK(hits[i] == 1);
}

TEST(threadpool_parallel_for_sum) {
    ThreadPool pool(4);
    const int64_t n = 100000;
    std::vector<int64_t> data(n);
    std::iota(data.begin(), data.end(), 1);
    std::atomic<int64_t> total{0};
    pool.parallel_for(n, [&](int64_t b, int64_t e) {
        int64_t local = 0;
        for (int64_t i = b; i < e; ++i) local += data[i];
        total.fetch_add(local);
    });
    CHECK(total.load() == n * (n + 1) / 2);
}

TEST(threadpool_start_stop_stress) {
    // Build and tear down many pools; join must be clean (no orphans/leaks).
    // Under ASan this exercises lifecycle correctness (Section 23).
    for (int iter = 0; iter < 50; ++iter) {
        ThreadPool pool(4);
        std::atomic<int64_t> acc{0};
        pool.parallel_for(1000, [&](int64_t b, int64_t e) {
            acc.fetch_add(e - b);
        });
        CHECK(acc.load() == 1000);
    }
    CHECK(true);
}

TEST(threadpool_empty_range_is_safe) {
    ThreadPool pool(4);
    bool called = false;
    pool.parallel_for(0, [&](int64_t, int64_t) { called = true; });
    CHECK(!called);
}
