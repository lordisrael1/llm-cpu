// The generation loop (Section 8), shared by the CLI and tests so the shipped
// path is the tested path. Prefill, then sample/emit/decode until a defined
// stop: EOS, length, context limit, Ctrl+C, or error (Section 24).
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "engine/result.h"
#include "engine/runtime.h"
#include "engine/sampler.h"

namespace engine {

enum class StopReason { Eos, Length, ContextLimit, Stopped, Error };

const char* to_string(StopReason r);

struct GenResult {
    std::vector<int32_t> tokens;  // emitted token ids (excludes EOS)
    StopReason reason = StopReason::Length;
};

// on_token (optional) is called for each emitted token, enabling streaming.
// stop_ids are additional token ids that end generation (e.g. chat <|eot_id|>),
// in addition to the model's EOS.
Result<GenResult> generate(Runtime& rt, Sampler& sampler,
                           const std::vector<int32_t>& prompt,
                           uint32_t max_new_tokens,
                           const std::function<void(int32_t)>& on_token = {},
                           const std::vector<int32_t>& stop_ids = {});

// Perplexity evaluation: how well the model predicts a fixed token stream.
struct PplResult {
    double nll_sum = 0.0;       // total negative log-likelihood, nats
    uint64_t n_predicted = 0;   // number of scored next-token predictions
    double ppl() const;         // exp(nll_sum / n_predicted)
};

// Chunked perplexity (llama.cpp convention): the stream is split into
// non-overlapping windows of `ctx` tokens, each evaluated with a fresh KV
// cache; the first token of each window is context only, never scored.
// `progress` (optional) is called after each window with (scored, total).
Result<PplResult> perplexity(
    const Model& m, const std::vector<int32_t>& tokens, uint32_t ctx,
    unsigned n_threads,
    const std::function<void(uint64_t, uint64_t)>& progress = {});

}  // namespace engine
