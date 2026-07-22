#include "engine/chat.h"
#include "engine/generate.h"
#include "engine/model.h"
#include "engine/runtime.h"
#include "engine/sampler.h"
#include "engine/tokenizer.h"
#include "test_framework.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace engine;

#ifndef MODEL_DIR
#define MODEL_DIR "."
#endif

namespace {
Tokenizer load_tok() {
    auto m = load_gguf(std::string(MODEL_DIR) + "/tiny.tok.gguf");
    return std::move(Tokenizer::from_gguf(m.value()).value());
}
bool contains(const std::vector<int32_t>& v, int32_t x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}
}  // namespace

TEST(chat_special_token_lookup) {
    Tokenizer tok = load_tok();
    CHECK(tok.token_to_id("<|begin_of_text|>") >= 0);
    CHECK(tok.token_to_id("<|start_header_id|>") >= 0);
    CHECK(tok.token_to_id("<|eot_id|>") >= 0);
    CHECK(tok.token_to_id("<|not_a_real_token|>") == -1);
}

TEST(chat_prompt_injects_special_ids) {
    Tokenizer tok = load_tok();
    auto ids = llama3_chat_prompt(tok, "", "hello");
    CHECK(!ids.empty());
    // Must start with <|begin_of_text|> and contain the header + eot markers.
    CHECK(ids.front() == tok.token_to_id("<|begin_of_text|>"));
    CHECK(contains(ids, tok.token_to_id("<|start_header_id|>")));
    CHECK(contains(ids, tok.token_to_id("<|end_header_id|>")));
    CHECK(contains(ids, tok.token_to_id("<|eot_id|>")));
    // Special tokens are injected as single ids, never BPE-encoded from text:
    // the literal "<|eot_id|>" string must NOT appear as raw bytes in the ids.
    auto raw = tok.encode("<|eot_id|>", false);
    CHECK(raw.size() > 1);  // as text it is many byte tokens...
    // ...but in the chat prompt it appears as exactly one id.
    int count_eot = 0;
    for (int32_t id : ids)
        if (id == tok.token_to_id("<|eot_id|>")) ++count_eot;
    CHECK(count_eot == 1);
}

TEST(chat_system_prompt_adds_system_header) {
    Tokenizer tok = load_tok();
    auto no_sys = llama3_chat_prompt(tok, "", "hi");
    auto with_sys = llama3_chat_prompt(tok, "You are helpful.", "hi");
    // The system turn adds tokens (another header block).
    CHECK(with_sys.size() > no_sys.size());
}

TEST(chat_fallback_when_no_special_tokens) {
    // The LTOK byte-BPE tokenizer has no Llama-3 specials -> empty (fallback).
    auto tr = Tokenizer::load(std::string(MODEL_DIR) + "/tokenizer.bin");
    CHECK(tr.ok());
    auto ids = llama3_chat_prompt(tr.value(), "", "hi");
    CHECK(ids.empty());
}

TEST(generate_stops_on_extra_stop_id) {
    // Verify the stop-token mechanism: if we mark the first greedily-produced
    // token as a stop id, generation must halt immediately (Eos reason).
    auto m = load_lem(std::string(MODEL_DIR) + "/tiny.lem");
    Model model = std::move(m.value());
    auto rt = Runtime::create(model, model.hp.max_seq);
    CHECK(rt.ok());

    // First, find the token greedy would emit.
    SamplerConfig sc;
    sc.greedy = true;
    Sampler probe(sc);
    auto first = generate(rt.value(), probe, {256, 72, 101}, 1);
    CHECK(first.ok());
    CHECK(first.value().tokens.size() == 1);
    int32_t t0 = first.value().tokens[0];

    // Now generate again with t0 as a stop id: should emit nothing and stop.
    auto rt2 = Runtime::create(model, model.hp.max_seq);
    Sampler s2(sc);
    auto gr = generate(rt2.value(), s2, {256, 72, 101}, 10, {}, {t0});
    CHECK(gr.ok());
    CHECK(gr.value().tokens.empty());
    CHECK(gr.value().reason == StopReason::Eos);
}
