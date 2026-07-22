#include "engine/speculative.h"

#include <algorithm>
#include <cmath>

#include "engine/bench.h"

namespace engine {
namespace {

int32_t argmax(const std::vector<float>& v) {
    int32_t best = 0;
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] > v[static_cast<size_t>(best)]) best = static_cast<int32_t>(i);
    return best;
}

// The round stages (ADR-011). Kept as an explicit vocabulary even though the CPU
// path runs them inline; it documents the pipeline the paper defines.
enum class Stage { Draft, Verify, Sample, Commit, UpdateK };

}  // namespace

void adaptive_k_update(std::vector<uint32_t>& K,
                       const std::vector<double>& latency, uint32_t k_max) {
    // Algorithm 1: temporal product P_i = T_i*K_i; M = max P_i; idle_i =
    // M - T_i*K_i; K'_i = idle_i / T_i; K_i = clamp(K_i + floor(K'_i), 1, k_max).
    const size_t n = K.size();
    if (n == 0) return;
    double M = 0.0;
    for (size_t i = 0; i < n; ++i) M = std::max(M, latency[i] * K[i]);
    for (size_t i = 0; i < n; ++i) {
        const double Ti = latency[i];
        double add = 0.0;
        if (Ti > 0.0) {
            const double idle = M - Ti * K[i];
            add = std::floor(idle / Ti);
        }
        long nk = static_cast<long>(K[i]) + static_cast<long>(add);
        if (nk < 1) nk = 1;
        if (nk > static_cast<long>(k_max)) nk = static_cast<long>(k_max);
        K[i] = static_cast<uint32_t>(nk);
    }
}

Result<SuperSpec> SuperSpec::create(const Model& target,
                                    const std::vector<const Model*>& drafts,
                                    uint32_t ctx, SuperSpecConfig cfg) {
    if (drafts.empty()) return usage_error("SuperSpec needs at least one drafter");
    if (cfg.init_k == 0 || cfg.init_k > cfg.k_max)
        return usage_error("init_k out of range");

    // Drafters must share the target's vocabulary (candidate tokens index the
    // same space) -- a hard requirement of speculative decoding.
    for (const Model* d : drafts) {
        if (d->hp.vocab_size != target.hp.vocab_size)
            return format_error("drafter vocab size differs from target");
    }

    auto tr = Runtime::create(target, ctx);
    if (!tr) return tr.error();

    SuperSpec ss;
    ss.cfg_ = cfg;
    ss.target_ = std::make_unique<Runtime>(std::move(tr.value()));
    for (const Model* d : drafts) {
        auto dr = Runtime::create(*d, ctx);
        if (!dr) return dr.error();
        ss.drafters_.push_back(std::move(dr.value()));
        ss.k_.push_back(cfg.init_k);
    }
    ss.metrics_.drafters.resize(ss.drafters_.size());
    for (size_t i = 0; i < ss.drafters_.size(); ++i)
        ss.metrics_.drafters[i].k = ss.k_[i];
    return Result<SuperSpec>(std::move(ss));
}

void SuperSpec::request_stop() {
    target_->request_stop();
    for (Runtime& d : drafters_) d.request_stop();
}

Result<GenResult> SuperSpec::generate(
    const std::vector<int32_t>& prompt, uint32_t max_new_tokens,
    const std::function<void(int32_t)>& on_token,
    const std::vector<int32_t>& stop_ids) {
    const size_t ND = drafters_.size();

    // Prefill the verifier and every drafter over the prompt.
    auto tp = target_->prefill(prompt);
    if (!tp) return tp.error();
    std::vector<float> tlog = std::move(tp.value());

    std::vector<std::vector<float>> dlog(ND);
    for (size_t i = 0; i < ND; ++i) {
        auto dp = drafters_[i].prefill(prompt);
        if (!dp) return dp.error();
        dlog[i] = std::move(dp.value());
    }

    const int32_t eos = target_->model_eos();
    auto is_stop = [&](int32_t t) {
        if (t == eos) return true;
        for (int32_t s : stop_ids)
            if (t == s) return true;
        return false;
    };
    GenResult res;
    res.reason = StopReason::Length;
    uint32_t committed = target_->pos();
    uint64_t emitted = 0;

    auto emit = [&](int32_t tok) {
        res.tokens.push_back(tok);
        if (on_token) on_token(tok);
        ++emitted;
        ++metrics_.emitted;
    };

    while (emitted < max_new_tokens) {
        if (target_->stop_requested()) { res.reason = StopReason::Stopped; break; }

        // ---- Stage: Draft (ADR-003 scheduler; run each drafter, then barrier).
        // On CPU we run drafters sequentially and time each (true parallelism
        // would give each drafter a thread; latencies still drive Algorithm 1).
        Stage stage = Stage::Draft;
        (void)stage;
        std::vector<std::vector<int32_t>> proposals(ND);
        std::vector<double> per_token_latency(ND, 0.0);
        Timer draft_timer;
        uint32_t maxK = 1;
        for (size_t i = 0; i < ND; ++i) {
            const uint32_t Ki = k_[i];
            Timer di;
            std::vector<float> dl = dlog[i];
            for (uint32_t s = 0; s < Ki; ++s) {
                int32_t t = argmax(dl);
                proposals[i].push_back(t);
                if (drafters_[i].at_capacity()) break;
                auto dr = drafters_[i].decode(t);
                if (!dr) break;
                dl = std::move(dr.value());
            }
            const double ms = di.millis();
            const size_t np = proposals[i].size();  // may be fewer than Ki
            per_token_latency[i] = np ? ms / static_cast<double>(np) : ms;
            metrics_.proposed += proposals[i].size();
            metrics_.drafters[i].proposed += proposals[i].size();
            maxK = std::max(maxK, static_cast<uint32_t>(proposals[i].size()));
        }
        metrics_.draft_ms += draft_timer.millis();

        // ---- Stage: Verify + Sample (ADR-006 array batch, ADR-008 global
        // optimal = longest accepted prefix). We compute the target's greedy
        // continuation once; each proposal is verified against it. Every emitted
        // token IS the target's greedy token, so acceptance forms a prefix
        // (ADR-009) and output equals plain greedy target.
        Timer verify_timer;
        std::vector<char> matching(ND, 1);
        std::vector<int32_t> round_tokens;
        bool stop = false;
        for (uint32_t d = 0; d < maxK; ++d) {
            const int32_t tt = argmax(tlog);  // target greedy at this depth
            // Stop tokens are never emitted -- identical to plain generate(), so
            // the output invariant (== greedy target) includes the stop token.
            if (is_stop(tt)) { res.reason = StopReason::Eos; stop = true; break; }
            round_tokens.push_back(tt);
            emit(tt);

            bool any = false;
            for (size_t i = 0; i < ND; ++i) {
                if (!matching[i]) continue;
                if (d < proposals[i].size() && proposals[i][d] == tt) {
                    any = true;
                    metrics_.drafters[i].accepted += 1;
                } else {
                    matching[i] = 0;  // never accept past a mismatch (ADR-009)
                }
            }
            if (any) metrics_.accepted += 1;

            if (emitted >= max_new_tokens) { res.reason = StopReason::Length; stop = true; }
            if (!stop) {
                if (target_->at_capacity()) { res.reason = StopReason::ContextLimit; stop = true; }
                else {
                    auto tr = target_->decode(tt);
                    if (!tr) { metrics_.verify_ms += verify_timer.millis(); return tr.error(); }
                    tlog = std::move(tr.value());
                }
            }
            if (stop) break;
            if (!any) break;  // correction token emitted; end the round
        }
        metrics_.verify_ms += verify_timer.millis();
        if (stop) break;

        // ---- Stage: Commit + Rollback (ADR-007 rewind instead of KV copy).
        // Resync every drafter to the committed sequence: rewind to the round's
        // start and replay the committed tokens, refreshing its logits.
        const uint32_t round_start = committed;
        committed += static_cast<uint32_t>(round_tokens.size());
        for (size_t i = 0; i < ND; ++i) {
            if (auto s = drafters_[i].rewind(round_start); !s) return s.error();
            std::vector<float> dl = dlog[i];
            for (int32_t t : round_tokens) {
                if (drafters_[i].at_capacity()) break;
                auto dr = drafters_[i].decode(t);
                if (!dr) return dr.error();
                dl = std::move(dr.value());
            }
            dlog[i] = std::move(dl);
        }

        // ---- Stage: UpdateK (ADR-004/005, Algorithm 1).
        if (cfg_.adaptive_k && ND > 1)
            adaptive_k_update(k_, per_token_latency, cfg_.k_max);
        for (size_t i = 0; i < ND; ++i) {
            metrics_.drafters[i].k = k_[i];
            metrics_.drafters[i].avg_latency_ms = per_token_latency[i];
        }
        ++metrics_.rounds;
    }

    return Result<GenResult>(std::move(res));
}

}  // namespace engine
