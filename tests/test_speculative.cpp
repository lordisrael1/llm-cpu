#include "engine/model.h"
#include "engine/sampler.h"
#include "engine/speculative.h"
#include "test_framework.h"
#include "ref_data.h"

#include <string>
#include <vector>

using namespace engine;

#ifndef MODEL_DIR
#define MODEL_DIR "."
#endif

namespace {
Model load(const char* f) {
    return std::move(load_lem(std::string(MODEL_DIR) + "/" + f).value());
}
}  // namespace

TEST(adaptive_k_algorithm1_fills_bubble) {
    // Two drafters: fast (1ms) and slow (4ms), both K=2. Slow drafter's product
    // = 8ms is the max; the fast drafter gets idle=8-2=6ms -> +floor(6/1)=6, so
    // K grows toward filling the bubble. Slow drafter (idle 0) stays put.
    std::vector<uint32_t> K = {2, 2};
    std::vector<double> lat = {1.0, 4.0};
    adaptive_k_update(K, lat, /*k_max=*/16);
    CHECK(K[0] == 8);   // 2 + floor(6/1)
    CHECK(K[1] == 2);   // slowest, idle 0
    // Clamps to k_max.
    std::vector<uint32_t> K2 = {2, 2};
    adaptive_k_update(K2, lat, /*k_max=*/5);
    CHECK(K2[0] == 5);
    CHECK(K2[1] == 2);
}

TEST(superspec_single_drafter_equals_greedy) {
    refdata::Reference ref;
    CHECK(refdata::load(std::string(MODEL_DIR) + "/reference.bin", ref));
    Model target = load("tiny.lem");
    Model draft = load("tiny.lem");  // draft == target: everything accepted

    auto ss = SuperSpec::create(target, {&draft}, target.hp.max_seq);
    CHECK(ss.ok());
    auto gr = ss.value().generate(ref.prompt,
                                  static_cast<uint32_t>(ref.greedy.size()));
    CHECK(gr.ok());
    // Correctness invariant: identical to plain greedy target output.
    CHECK(gr.value().tokens == ref.greedy);
    // With draft == target, every proposed token should be accepted.
    const SpecMetrics& m = ss.value().metrics();
    CHECK(m.accepted == m.proposed);
    CHECK(m.acceptance_rate() > 0.99);
}

TEST(superspec_multidrafter_equals_greedy) {
    // Heterogeneous drafters (F32, Q8, Q4) + adaptive K must STILL produce the
    // exact target greedy output -- only speed differs (ADR-008 invariant).
    refdata::Reference ref;
    CHECK(refdata::load(std::string(MODEL_DIR) + "/reference.bin", ref));
    Model target = load("tiny.lem");
    Model d0 = load("tiny.q4.lem");
    Model d1 = load("tiny.q8.lem");
    Model d2 = load("tiny.lem");

    SuperSpecConfig cfg;
    cfg.init_k = 4;
    cfg.k_max = 12;
    cfg.adaptive_k = true;
    auto ss = SuperSpec::create(target, {&d0, &d1, &d2}, target.hp.max_seq, cfg);
    CHECK(ss.ok());
    auto gr = ss.value().generate(ref.prompt,
                                  static_cast<uint32_t>(ref.greedy.size()));
    CHECK(gr.ok());
    CHECK(gr.value().tokens == ref.greedy);
    CHECK(ss.value().metrics().rounds >= 1);
    CHECK(ss.value().metrics().drafters.size() == 3);
}

TEST(superspec_rejects_vocab_mismatch) {
    Model target = load("tiny.lem");
    // Fabricate a mismatch by lying about vocab via a second model we mutate.
    Model draft = load("tiny.lem");
    draft.hp.vocab_size += 1;  // force the guard
    auto ss = SuperSpec::create(target, {&draft}, target.hp.max_seq);
    CHECK(!ss.ok());
    CHECK(ss.error().kind == ErrorKind::Format);
}

TEST(superspec_needs_a_drafter) {
    Model target = load("tiny.lem");
    auto ss = SuperSpec::create(target, {}, target.hp.max_seq);
    CHECK(!ss.ok());
    CHECK(ss.error().kind == ErrorKind::Usage);
}

TEST(superspec_stops_on_stop_id_without_emitting) {
    // Mark the first greedily-produced token as a stop id: SuperSpec must halt
    // immediately, emit nothing, and report Eos -- identical to generate().
    refdata::Reference ref;
    CHECK(refdata::load(std::string(MODEL_DIR) + "/reference.bin", ref));
    CHECK(!ref.greedy.empty());
    Model target = load("tiny.lem");
    Model draft = load("tiny.lem");
    auto ss = SuperSpec::create(target, {&draft}, target.hp.max_seq);
    CHECK(ss.ok());
    auto gr = ss.value().generate(ref.prompt, 10, {}, {ref.greedy[0]});
    CHECK(gr.ok());
    CHECK(gr.value().tokens.empty());
    CHECK(gr.value().reason == StopReason::Eos);
}

TEST(runtime_rewind_reproduces_tokens) {
    // Rewinding the cache and re-decoding must reproduce identical logits/tokens
    // -- the property SuperSpec's rollback relies on (ADR-007).
    Model m = load("tiny.lem");
    auto rt = Runtime::create(m, m.hp.max_seq);
    CHECK(rt.ok());
    Runtime& r = rt.value();
    CHECK(r.prefill({256, 72, 101}).ok());
    uint32_t mark = r.pos();
    auto a = r.decode(108);
    size_t ta = 0;
    for (size_t i = 1; i < a.value().size(); ++i)
        if (a.value()[i] > a.value()[ta]) ta = i;
    // rewind and redo the same decode
    CHECK(r.rewind(mark).ok());
    auto b = r.decode(108);
    size_t tb = 0;
    for (size_t i = 1; i < b.value().size(); ++i)
        if (b.value()[i] > b.value()[tb]) tb = i;
    CHECK(ta == tb);
}
