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

}  // namespace engine
