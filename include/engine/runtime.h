// Runtime: the generation state machine (Section 23, ADR-024). Owns the KV
// cache and a reused activation arena (ADR-012). One generation at a time; the
// cache position advances exactly once per accepted token, in one place.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include "engine/kv_cache.h"
#include "engine/model.h"
#include "engine/result.h"
#include "engine/threadpool.h"

namespace engine {

enum class RunState { Idle, Decoding, Done, Failed };

struct MemoryEstimate {
    uint64_t weights = 0;
    uint64_t kv_cache = 0;
    uint64_t arena = 0;
    uint64_t total = 0;
};

// Estimate the memory a session needs (Section 24). `weights_bytes` is the model
// file size.
MemoryEstimate estimate_memory(const HParams& hp, uint32_t ctx,
                               uint64_t weights_bytes);

// Refuse with an actionable Resource error if the estimate exceeds `budget`.
Status preflight_memory(const HParams& hp, uint32_t ctx, uint64_t weights_bytes,
                        uint64_t budget);

class Runtime {
public:
    // ctx in [1, max_seq]. Validates the model's tensors up front. n_threads>=1
    // builds a persistent pool (ADR-009); 1 runs fully serial.
    static Result<Runtime> create(const Model& m, uint32_t ctx,
                                  unsigned n_threads = 1);

    Runtime(Runtime&&) = default;
    Runtime& operator=(Runtime&&) = default;
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    // Prefill the prompt (Idle -> Decoding); returns logits [vocab] at the last
    // position. Rejects empty prompts and prompts longer than the context.
    Result<std::vector<float>> prefill(const std::vector<int32_t>& tokens);

    // Consume one token at the current position; returns next logits [vocab].
    // At capacity, returns a Resource error ("context limit reached") and moves
    // to Done -- a defined event, never a silent wrap (Section 24).
    Result<std::vector<float>> decode(int32_t token);

    // Roll the cache position back to `position` (<= pos). Used by speculative
    // decoding to discard rejected draft tokens; the stale K/V beyond `position`
    // is simply overwritten on the next decode (Section 23: pos is the only
    // cross-step state).
    Status rewind(uint32_t position);

    uint32_t pos() const { return pos_; }
    uint32_t context() const { return ctx_; }
    RunState state() const { return state_; }
    int32_t model_eos() const { return m_->hp.eos_id; }
    bool at_capacity() const { return pos_ >= ctx_; }

    // Set from a console handler; the caller's loop checks it per token.
    void request_stop() { stop_->store(true); }
    bool stop_requested() const { return stop_->load(); }

private:
    Runtime(const Model& m, uint32_t ctx, unsigned n_threads);
    // The single per-token code path; writes cache at `position`.
    Status step(int32_t token, uint32_t position, bool want_logits,
                std::vector<float>& logits_out);
    // Matvec y[o]=dot(W[o,:],x), dispatched on the weight's dtype (F32/Q8_0/
    // Q4_0) and parallel over output rows when a pool exists.
    void mv_t(const Tensor& W, const float* x, float* y, int64_t out, int64_t in);
    const Tensor* wt(const std::string& name) const;

    const Model* m_ = nullptr;
    uint32_t ctx_ = 0;
    uint32_t pos_ = 0;
    RunState state_ = RunState::Idle;
    std::unique_ptr<std::atomic<bool>> stop_;
    std::unique_ptr<KVCache> kv_;
    std::unique_ptr<ThreadPool> pool_;  // null when single-threaded

    // Reused activation arena (no hot-path allocation).
    std::vector<float> x_, xn_, q_, kbuf_, vbuf_, attn_, scores_, gate_, up_,
        tmp_, xf_;
};

}  // namespace engine
