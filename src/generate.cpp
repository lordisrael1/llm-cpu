#include "engine/generate.h"

#include <algorithm>
#include <cmath>

namespace engine {

const char* to_string(StopReason r) {
    switch (r) {
        case StopReason::Eos:          return "eos";
        case StopReason::Length:       return "length";
        case StopReason::ContextLimit: return "context-limit";
        case StopReason::Stopped:      return "stopped";
        case StopReason::Error:        return "error";
    }
    return "unknown";
}

Result<GenResult> generate(Runtime& rt, Sampler& sampler,
                           const std::vector<int32_t>& prompt,
                           uint32_t max_new_tokens,
                           const std::function<void(int32_t)>& on_token,
                           const std::vector<int32_t>& stop_ids) {
    auto pr = rt.prefill(prompt);
    if (!pr) return pr.error();
    std::vector<float> logits = std::move(pr.value());

    const int32_t eos = rt.model_eos();
    auto is_stop = [&](int32_t t) {
        if (t == eos) return true;
        for (int32_t s : stop_ids)
            if (t == s) return true;
        return false;
    };
    GenResult res;
    res.reason = StopReason::Length;

    for (uint32_t step = 0; step < max_new_tokens; ++step) {
        // Ctrl+C is checked once per token; partial output is already emitted.
        if (rt.stop_requested()) {
            res.reason = StopReason::Stopped;
            break;
        }
        int32_t tok = sampler.sample(logits);
        if (is_stop(tok)) {
            res.reason = StopReason::Eos;
            break;
        }
        res.tokens.push_back(tok);
        if (on_token) on_token(tok);

        if (step + 1 == max_new_tokens) {
            res.reason = StopReason::Length;
            break;
        }
        auto dr = rt.decode(tok);
        if (!dr) {
            // Context limit is a defined stop, not an error (Section 24).
            if (dr.error().kind == ErrorKind::Resource) {
                res.reason = StopReason::ContextLimit;
                break;
            }
            return dr.error();
        }
        logits = std::move(dr.value());
    }
    return Result<GenResult>(std::move(res));
}

double PplResult::ppl() const {
    return n_predicted ? std::exp(nll_sum / static_cast<double>(n_predicted))
                       : 0.0;
}

// -log softmax(logits)[target], computed in double with max subtraction.
static double token_nll(const std::vector<float>& logits, int32_t target) {
    const float mx = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (float v : logits) sum += std::exp(static_cast<double>(v - mx));
    return std::log(sum) - static_cast<double>(logits[target] - mx);
}

Result<PplResult> perplexity(
    const Model& m, const std::vector<int32_t>& tokens, uint32_t ctx,
    unsigned n_threads,
    const std::function<void(uint64_t, uint64_t)>& progress) {
    if (tokens.size() < 2)
        return usage_error("perplexity needs at least 2 tokens");
    for (int32_t t : tokens)
        if (t < 0 || static_cast<uint32_t>(t) >= m.hp.vocab_size)
            return format_error("token id out of range: " + std::to_string(t));

    // Every token except the first of each window is scored.
    const uint64_t n = tokens.size();
    uint64_t total = 0;
    for (uint64_t s = 0; s + 1 < n; s += ctx)
        total += std::min<uint64_t>(n - s, ctx) - 1;

    PplResult res;
    for (uint64_t s = 0; s + 1 < n; s += ctx) {
        const uint64_t len = std::min<uint64_t>(n - s, ctx);
        if (len < 2) break;
        auto rt = Runtime::create(m, ctx, n_threads);
        if (!rt) return rt.error();
        auto lr = rt.value().prefill({tokens[s]});
        if (!lr) return lr.error();
        std::vector<float> logits = std::move(lr.value());
        for (uint64_t i = 1; i < len; ++i) {
            res.nll_sum += token_nll(logits, tokens[s + i]);
            ++res.n_predicted;
            if (i + 1 < len) {
                auto dr = rt.value().decode(tokens[s + i]);
                if (!dr) return dr.error();
                logits = std::move(dr.value());
            }
        }
        if (progress) progress(res.n_predicted, total);
    }
    return Result<PplResult>(std::move(res));
}

}  // namespace engine
