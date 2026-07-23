#include "engine/runtime.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <string>

#include "engine/ops.h"
#include "engine/quant.h"

namespace engine {
namespace {

const float* ptr(const Model& m, const std::string& name) {
    const Tensor* t = m.find(name);
    assert(t != nullptr);
    return t->data;
}

}  // namespace

MemoryEstimate estimate_memory(const HParams& hp, uint32_t ctx,
                               uint64_t weights_bytes) {
    MemoryEstimate e;
    e.weights = weights_bytes;
    const uint64_t kv_dim = static_cast<uint64_t>(hp.n_kv_heads) * hp.head_dim;
    // K and V, both float32, across all layers and the full context.
    e.kv_cache = 2ull * hp.n_layers * ctx * kv_dim * sizeof(float);
    // Arena: a handful of per-token vectors (generous upper bound).
    const uint64_t qd = static_cast<uint64_t>(hp.n_heads) * hp.head_dim;
    e.arena = (6ull * hp.dim + 2ull * qd + 2ull * hp.hidden_dim + hp.vocab_size +
               ctx) * sizeof(float);
    e.total = e.weights + e.kv_cache + e.arena;
    return e;
}

Status preflight_memory(const HParams& hp, uint32_t ctx, uint64_t weights_bytes,
                        uint64_t budget) {
    MemoryEstimate e = estimate_memory(hp, ctx, weights_bytes);
    if (e.total > budget) {
        return resource_error(
            "estimated memory " + std::to_string(e.total) +
            " bytes exceeds budget " + std::to_string(budget) +
            " bytes; try a smaller --ctx or a smaller quant");
    }
    return Status::ok_status();
}

Runtime::Runtime(const Model& m, uint32_t ctx, unsigned n_threads,
                 KVSelectConfig select)
    : m_(&m), ctx_(ctx), select_(select),
      stop_(std::make_unique<std::atomic<bool>>(false)) {
    const HParams& hp = m.hp;
    const uint32_t kv_dim = hp.n_kv_heads * hp.head_dim;
    kv_ = std::make_unique<KVCache>(hp.n_layers, ctx, kv_dim);
    if (n_threads > 1) pool_ = std::make_unique<ThreadPool>(n_threads);
    if (select_.enabled) {
        slot_abs_.assign(ctx, 0);
        score_.assign(ctx, 0.0f);
        score_row_.assign(ctx, 0.0f);
        score_hist_.assign(select_.score_window, std::vector<float>(ctx, 0.0f));
    }

    const int dim = static_cast<int>(hp.dim);
    const int qd = static_cast<int>(hp.n_heads) * static_cast<int>(hp.head_dim);
    const int kvd = static_cast<int>(kv_dim);
    x_.assign(dim, 0.0f);
    xn_.assign(dim, 0.0f);
    q_.assign(qd, 0.0f);
    kbuf_.assign(kvd, 0.0f);
    vbuf_.assign(kvd, 0.0f);
    attn_.assign(qd, 0.0f);
    scores_.assign(ctx, 0.0f);
    gate_.assign(hp.hidden_dim, 0.0f);
    up_.assign(hp.hidden_dim, 0.0f);
    tmp_.assign(dim, 0.0f);
    xf_.assign(dim, 0.0f);
}

Result<Runtime> Runtime::create(const Model& m, uint32_t ctx,
                                unsigned n_threads, KVSelectConfig select) {
    if (auto s = validate_llama_tensors(m); !s) return s.error();
    if (ctx == 0 || ctx > m.hp.max_seq)
        return usage_error("context " + std::to_string(ctx) +
                           " out of range [1, " + std::to_string(m.hp.max_seq) +
                           "]");
    if (n_threads < 1) n_threads = 1;
    // Fallback (ADR-010): the policy only applies if the budget is smaller than
    // the context and can hold the protected initial+recent tokens plus room
    // for at least one key token.
    if (select.enabled) {
        if (select.score_window == 0) select.score_window = 1;
        if (select.budget >= ctx ||
            select.budget <= select.initial + select.recent) {
            select.enabled = false;
        }
    }
    return Result<Runtime>(Runtime(m, ctx, n_threads, select));
}

const Tensor* Runtime::wt(const std::string& name) const {
    const Tensor* t = m_->find(name);
    assert(t != nullptr);
    return t;
}

// Parallel over output rows; each row is computed entirely by one unit in the
// same order, so results are bit-identical to the serial path (ADR-019/024).
// Dequantizes on the fly for Q8_0/Q4_0 weights (Section 9).
void Runtime::mv_t(const Tensor& W, const float* x, float* y, int64_t out,
                   int64_t in) {
    auto row = [&](int64_t o) {
        switch (W.type) {
            case DType::F32:
                y[o] = dot(W.data + o * in, x, in);
                break;
            case DType::Q8_0:
                y[o] = dot_q8_0(W.qbytes + o * (in / QK) * Q8_0_BLOCK_BYTES, x, in);
                break;
            case DType::Q4_0:
                y[o] = dot_q4_0(W.qbytes + o * (in / QK) * Q4_0_BLOCK_BYTES, x, in);
                break;
            case DType::Q8_0F:
                y[o] = dot_q8_0f(W.qbytes + o * (in / QK) * Q8_0F_BLOCK_BYTES, x, in);
                break;
            case DType::Q6_K:
                y[o] = dot_q6_k(W.qbytes + o * (in / QK_K) * Q6_K_BLOCK_BYTES, x, in);
                break;
            case DType::F16:
                y[o] = dot_f16(W.qbytes + o * in * 2, x, in);
                break;
            case DType::Q4_1:
                y[o] = dot_q4_1(W.qbytes + o * (in / QK) * Q4_1_BLOCK_BYTES, x, in);
                break;
            case DType::Q5_0:
                y[o] = dot_q5_0(W.qbytes + o * (in / QK) * Q5_0_BLOCK_BYTES, x, in);
                break;
            case DType::Q5_1:
                y[o] = dot_q5_1(W.qbytes + o * (in / QK) * Q5_1_BLOCK_BYTES, x, in);
                break;
            case DType::Q4_K:
                y[o] = dot_q4_k(W.qbytes + o * (in / QK_K) * Q4_K_BLOCK_BYTES, x, in);
                break;
            case DType::Q5_K:
                y[o] = dot_q5_k(W.qbytes + o * (in / QK_K) * Q5_K_BLOCK_BYTES, x, in);
                break;
        }
    };
    if (pool_) {
        pool_->parallel_for(out, [&](int64_t b, int64_t e) {
            for (int64_t o = b; o < e; ++o) row(o);
        });
    } else {
        for (int64_t o = 0; o < out; ++o) row(o);
    }
}

// The single per-token code path (Section 23). Rotates Q/K by `abs_pos`, writes
// this token's K/V at the live slot, attends over live slots. When Initial-Key
// Cache is active it also aggregates the attention weights into the Score Sum
// (reusing the already-computed softmax rows -- zero extra FLOPs).
Status Runtime::step(int32_t token, uint32_t abs_pos, bool want_logits,
                     std::vector<float>& logits_out) {
    const HParams& hp = *&m_->hp;
    if (token < 0 || static_cast<uint32_t>(token) >= hp.vocab_size)
        return internal_error("token id out of range: " + std::to_string(token));

    const bool sel = select_.enabled;
    const uint32_t slot = sel ? n_active_ : abs_pos;   // storage index
    assert(slot < ctx_);
    const uint32_t n_attend = slot + 1;                // live positions [0, slot]

    const int dim = static_cast<int>(hp.dim);
    const int hd = static_cast<int>(hp.head_dim);
    const int nH = static_cast<int>(hp.n_heads);
    const int nKV = static_cast<int>(hp.n_kv_heads);
    const int qd = nH * hd;
    const int hidden = static_cast<int>(hp.hidden_dim);
    const int group = nH / nKV;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float eps = hp.rms_eps;
    const float theta = hp.rope_theta;

    // Embedding lookup: reconstruct the token's row. token_embd may be F32 or
    // any supported quant type (Q6_K for tied-embedding models like Llama-3.2).
    const Tensor* emb = wt("token_embd.weight");
    const int64_t erow = static_cast<int64_t>(token);
    switch (emb->type) {
        case DType::F32:
            std::memcpy(x_.data(), emb->data + erow * dim, sizeof(float) * dim);
            break;
        case DType::Q8_0:
            dequant_q8_0(emb->qbytes + erow * (dim / QK) * Q8_0_BLOCK_BYTES, x_.data(), dim);
            break;
        case DType::Q4_0:
            dequant_q4_0(emb->qbytes + erow * (dim / QK) * Q4_0_BLOCK_BYTES, x_.data(), dim);
            break;
        case DType::Q8_0F:
            dequant_q8_0f(emb->qbytes + erow * (dim / QK) * Q8_0F_BLOCK_BYTES, x_.data(), dim);
            break;
        case DType::Q6_K:
            dequant_q6_k(emb->qbytes + erow * (dim / QK_K) * Q6_K_BLOCK_BYTES, x_.data(), dim);
            break;
        case DType::F16:
            dequant_f16(emb->qbytes + erow * dim * 2, x_.data(), dim);
            break;
        case DType::Q4_1:
            dequant_q4_1(emb->qbytes + erow * (dim / QK) * Q4_1_BLOCK_BYTES, x_.data(), dim);
            break;
        case DType::Q5_0:
            dequant_q5_0(emb->qbytes + erow * (dim / QK) * Q5_0_BLOCK_BYTES, x_.data(), dim);
            break;
        case DType::Q5_1:
            dequant_q5_1(emb->qbytes + erow * (dim / QK) * Q5_1_BLOCK_BYTES, x_.data(), dim);
            break;
        case DType::Q4_K:
            dequant_q4_k(emb->qbytes + erow * (dim / QK_K) * Q4_K_BLOCK_BYTES, x_.data(), dim);
            break;
        case DType::Q5_K:
            dequant_q5_k(emb->qbytes + erow * (dim / QK_K) * Q5_K_BLOCK_BYTES, x_.data(), dim);
            break;
    }

    // Score Sum accumulator for this step (aggregated across layers and heads).
    if (sel)
        for (uint32_t s = 0; s < n_attend; ++s) score_row_[s] = 0.0f;

    for (uint32_t L = 0; L < hp.n_layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        const float* an = ptr(*m_, p + "attn_norm.weight");
        const Tensor* wq = wt(p + "attn_q.weight");
        const Tensor* wk = wt(p + "attn_k.weight");
        const Tensor* wv = wt(p + "attn_v.weight");
        const Tensor* wo = wt(p + "attn_output.weight");

        rmsnorm(x_.data(), an, xn_.data(), dim, eps);
        mv_t(*wq, xn_.data(), q_.data(), qd, dim);
        mv_t(*wk, xn_.data(), kbuf_.data(), nKV * hd, dim);
        mv_t(*wv, xn_.data(), vbuf_.data(), nKV * hd, dim);

        for (int h = 0; h < nH; ++h)
            rope_inplace(&q_[h * hd], static_cast<int>(abs_pos), hd, theta);
        for (int h = 0; h < nKV; ++h)
            rope_inplace(&kbuf_[h * hd], static_cast<int>(abs_pos), hd, theta);

        // Append this token's K/V at the live slot (single writer).
        std::memcpy(kv_->k_row(L, slot), kbuf_.data(), sizeof(float) * nKV * hd);
        std::memcpy(kv_->v_row(L, slot), vbuf_.data(), sizeof(float) * nKV * hd);

        // Causal attention over live slots [0, slot], GQA-aware.
        for (int h = 0; h < nH; ++h) {
            const int kvh = h / group;
            const float* qh = &q_[h * hd];
            for (uint32_t s = 0; s < n_attend; ++s) {
                const float* ks = kv_->k_row(L, s) + kvh * hd;
                scores_[s] = dot(qh, ks, hd) * scale;
            }
            softmax_inplace(scores_.data(), static_cast<int64_t>(n_attend));
            float* outp = &attn_[h * hd];
            for (int d = 0; d < hd; ++d) outp[d] = 0.0f;
            for (uint32_t s = 0; s < n_attend; ++s) {
                const float* vs = kv_->v_row(L, s) + kvh * hd;
                const float w = scores_[s];
                for (int d = 0; d < hd; ++d) outp[d] += w * vs[d];
            }
            // Reuse the softmax weights as the token-importance signal (ADR-007).
            if (sel)
                for (uint32_t s = 0; s < n_attend; ++s) score_row_[s] += scores_[s];
        }

        mv_t(*wo, attn_.data(), tmp_.data(), dim, qd);
        for (int d = 0; d < dim; ++d) x_[d] += tmp_[d];

        const float* fn = ptr(*m_, p + "ffn_norm.weight");
        const Tensor* wg = wt(p + "ffn_gate.weight");
        const Tensor* wu = wt(p + "ffn_up.weight");
        const Tensor* wd = wt(p + "ffn_down.weight");
        rmsnorm(x_.data(), fn, xn_.data(), dim, eps);
        mv_t(*wg, xn_.data(), gate_.data(), hidden, dim);
        mv_t(*wu, xn_.data(), up_.data(), hidden, dim);
        for (int j = 0; j < hidden; ++j) gate_[j] = silu(gate_[j]) * up_[j];
        mv_t(*wd, gate_.data(), tmp_.data(), dim, hidden);
        for (int d = 0; d < dim; ++d) x_[d] += tmp_[d];
    }

    if (want_logits) {
        const float* on = ptr(*m_, "output_norm.weight");
        rmsnorm(x_.data(), on, xf_.data(), dim, eps);
        // Tied embeddings: fall back to token_embd.weight if there is no
        // separate output projection.
        const Tensor* ow = m_->find("output.weight");
        if (!ow) ow = wt("token_embd.weight");
        const int vocab = static_cast<int>(hp.vocab_size);
        logits_out.assign(vocab, 0.0f);
        mv_t(*ow, xf_.data(), logits_out.data(), vocab, dim);
        if (!all_finite(logits_out.data(), vocab))
            return internal_error("non-finite logits");
    }

    if (sel) {
        slot_abs_[slot] = abs_pos;
        // The new slot has no prior history; zero it across the whole window.
        score_[slot] = 0.0f;
        for (uint32_t w = 0; w < select_.score_window; ++w)
            score_hist_[w][slot] = 0.0f;
        // Rolling Score Sum: drop the row leaving the window, add this step's row.
        std::vector<float>& oldest = score_hist_[hist_pos_];
        for (uint32_t s = 0; s < n_attend; ++s) {
            score_[s] -= oldest[s];
            oldest[s] = score_row_[s];
            score_[s] += score_row_[s];
        }
        hist_pos_ = (hist_pos_ + 1) % select_.score_window;
    }
    n_active_ = slot + 1;
    return Status::ok_status();
}

// Initial-Key Cache eviction (ADR-008). Keep initial + recent + top-k middle by
// Score Sum; compact survivors into contiguous slots, preserving order.
void Runtime::evict_and_compact(uint32_t abs_pos) {
    const uint32_t budget = select_.budget;
    if (n_active_ <= budget) return;

    std::vector<char> keep(n_active_, 0);
    const uint32_t recent_start =
        (abs_pos + 1 > select_.recent) ? (abs_pos + 1 - select_.recent) : 0;
    uint32_t protectedn = 0;
    for (uint32_t s = 0; s < n_active_; ++s) {
        const uint32_t a = slot_abs_[s];
        if (a < select_.initial || a >= recent_start) {  // initial or recent
            keep[s] = 1;
            ++protectedn;
        }
    }
    // Fill the remaining budget with the highest-Score-Sum middle tokens.
    uint32_t key_budget = budget > protectedn ? budget - protectedn : 0;
    if (key_budget > 0) {
        std::vector<uint32_t> cand;
        cand.reserve(n_active_ - protectedn);
        for (uint32_t s = 0; s < n_active_; ++s)
            if (!keep[s]) cand.push_back(s);
        std::sort(cand.begin(), cand.end(),
                  [&](uint32_t a, uint32_t b) { return score_[a] > score_[b]; });
        const uint32_t take = std::min<uint32_t>(key_budget,
                                                 static_cast<uint32_t>(cand.size()));
        for (uint32_t i = 0; i < take; ++i) keep[cand[i]] = 1;
    }

    // Compact survivors in slot order (== ascending absolute position).
    uint32_t w = 0;
    for (uint32_t s = 0; s < n_active_; ++s) {
        if (!keep[s]) continue;
        if (w != s) {
            for (uint32_t L = 0; L < m_->hp.n_layers; ++L) kv_->copy_slot(L, w, s);
            slot_abs_[w] = slot_abs_[s];
            score_[w] = score_[s];
            for (uint32_t win = 0; win < select_.score_window; ++win)
                score_hist_[win][w] = score_hist_[win][s];
        }
        ++w;
    }
    n_active_ = w;
}

Result<std::vector<float>> Runtime::prefill(
    const std::vector<int32_t>& tokens) {
    if (state_ != RunState::Idle)
        return internal_error("prefill called in wrong state");
    if (tokens.empty()) return usage_error("empty prompt");
    // With Initial-Key Cache the prompt is evicted online, so it may exceed ctx;
    // otherwise it must fit the cache.
    if (!select_.enabled && tokens.size() > ctx_)
        return resource_error("prompt length " + std::to_string(tokens.size()) +
                              " exceeds context " + std::to_string(ctx_));

    std::vector<float> logits;
    const size_t T = tokens.size();
    for (size_t i = 0; i < T; ++i) {
        const bool last = (i + 1 == T);
        const uint32_t a = pos_;
        Status st = step(tokens[i], a, last, logits);
        if (!st) {
            state_ = RunState::Failed;
            return st.error();
        }
        ++pos_;  // absolute position advances exactly once per accepted token
        if (select_.enabled) evict_and_compact(a);
    }
    state_ = RunState::Decoding;
    return Result<std::vector<float>>(std::move(logits));
}

Status Runtime::rewind(uint32_t position) {
    if (state_ != RunState::Decoding)
        return internal_error("rewind called in wrong state");
    if (select_.enabled)
        return internal_error("rewind not supported with Initial-Key Cache");
    if (position > pos_)
        return internal_error("rewind position exceeds current position");
    pos_ = position;  // stale K/V beyond here is overwritten on next decode
    n_active_ = position;
    return Status::ok_status();
}

Result<std::vector<float>> Runtime::decode(int32_t token) {
    if (state_ != RunState::Decoding)
        return internal_error("decode called in wrong state");
    // Full attention is bounded by the cache slots; Initial-Key Cache keeps the
    // live set within budget, so it is not positionally limited (long context,
    // bounded memory).
    if (!select_.enabled && pos_ >= ctx_) {
        state_ = RunState::Done;
        return resource_error("context limit reached");
    }
    std::vector<float> logits;
    const uint32_t a = pos_;
    Status st = step(token, a, true, logits);
    if (!st) {
        state_ = RunState::Failed;
        return st.error();
    }
    ++pos_;
    if (select_.enabled) evict_and_compact(a);
    return Result<std::vector<float>>(std::move(logits));
}

}  // namespace engine
