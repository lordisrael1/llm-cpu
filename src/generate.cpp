#include "engine/generate.h"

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

}  // namespace engine
