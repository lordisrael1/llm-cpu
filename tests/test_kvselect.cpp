#include "engine/generate.h"
#include "engine/model.h"
#include "engine/runtime.h"
#include "engine/sampler.h"
#include "test_framework.h"
#include "ref_data.h"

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

std::vector<int32_t> greedy(Runtime& rt, const std::vector<int32_t>& prompt,
                            uint32_t n) {
    SamplerConfig sc;
    sc.greedy = true;
    Sampler s(sc);
    return std::move(generate(rt, s, prompt, n).value().tokens);
}
}  // namespace

TEST(kvselect_fallback_equals_full_attention) {
    // ADR-010: budget >= ctx disables selection -> identical to full attention,
    // which matches the reference greedy output exactly.
    refdata::Reference ref;
    CHECK(refdata::load(std::string(MODEL_DIR) + "/reference.bin", ref));
    Model m = load_model();

    KVSelectConfig sel;
    sel.enabled = true;
    sel.budget = m.hp.max_seq;  // >= ctx -> fallback
    auto rt = Runtime::create(m, m.hp.max_seq, 1, sel);
    CHECK(rt.ok());
    CHECK(!rt.value().kv_select_active());  // fell back
    auto toks = greedy(rt.value(), ref.prompt,
                       static_cast<uint32_t>(ref.greedy.size()));
    CHECK(toks == ref.greedy);
}

TEST(kvselect_large_budget_matches_full) {
    // A budget larger than the whole run never evicts, so output is identical to
    // full attention even though the policy is "active".
    refdata::Reference ref;
    CHECK(refdata::load(std::string(MODEL_DIR) + "/reference.bin", ref));
    Model m = load_model();

    KVSelectConfig sel;
    sel.enabled = true;
    sel.initial = 2;
    sel.recent = 8;
    sel.budget = 100;  // prompt(6)+24 gen = 30 < 100 -> no eviction
    auto rt = Runtime::create(m, m.hp.max_seq, 1, sel);
    CHECK(rt.ok());
    CHECK(rt.value().kv_select_active());
    auto toks = greedy(rt.value(), ref.prompt,
                       static_cast<uint32_t>(ref.greedy.size()));
    CHECK(toks == ref.greedy);
}

TEST(kvselect_stays_within_budget) {
    // With a tiny budget and long generation, live slots must never exceed the
    // budget -- bounded KV memory for a long sequence.
    Model m = load_model();
    KVSelectConfig sel;
    sel.enabled = true;
    sel.initial = 2;
    sel.recent = 8;
    sel.budget = 16;
    auto rt = Runtime::create(m, m.hp.max_seq, 1, sel);
    CHECK(rt.ok());
    CHECK(rt.value().kv_select_active());

    SamplerConfig sc;
    sc.greedy = true;
    Sampler s(sc);
    // Generate far more tokens than the budget; must not error or overrun.
    auto gr = generate(rt.value(), s, {256, 72, 101, 108, 108, 111}, 100);
    CHECK(gr.ok());
    CHECK(gr.value().tokens.size() == 100);           // not context-limited
    CHECK(rt.value().live_slots() <= sel.budget);     // bounded memory
}

TEST(kvselect_long_prompt_beyond_ctx) {
    // The prompt itself can exceed the budget: it is evicted online. (ctx is the
    // cache capacity; budget < ctx.)
    Model m = load_model();
    KVSelectConfig sel;
    sel.enabled = true;
    sel.initial = 2;
    sel.recent = 8;
    sel.budget = 20;
    auto rt = Runtime::create(m, m.hp.max_seq, 1, sel);
    CHECK(rt.ok());
    // A prompt longer than the budget (but within ctx capacity here).
    std::vector<int32_t> prompt;
    prompt.push_back(256);
    for (int i = 0; i < 60; ++i) prompt.push_back(65 + (i % 26));
    auto pr = rt.value().prefill(prompt);
    CHECK(pr.ok());
    CHECK(rt.value().live_slots() <= sel.budget);
}

TEST(kvselect_config_defaults_disabled) {
    // Default runtime has no selection (full attention).
    Model m = load_model();
    auto rt = Runtime::create(m, m.hp.max_seq);
    CHECK(rt.ok());
    CHECK(!rt.value().kv_select_active());
}
