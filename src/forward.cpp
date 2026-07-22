#include "engine/forward.h"

#include <cassert>
#include <cmath>
#include <cstring>

#include "engine/ops.h"

namespace engine {
namespace {

const float* ptr(const Model& m, const std::string& name) {
    const Tensor* t = m.find(name);
    assert(t != nullptr);  // presence guaranteed by validate_llama_tensors
    return t->data;
}

void capture_last(ForwardCapture* cap, const char* name, const float* x,
                  int T, int dim) {
    if (!cap) return;
    const float* last = x + static_cast<int64_t>(T - 1) * dim;
    cap->vecs[name] = std::vector<float>(last, last + dim);
}

}  // namespace

Result<std::vector<float>> forward_prefill(const Model& m,
                                           const std::vector<int32_t>& tokens,
                                           ForwardCapture* cap) {
    if (auto s = validate_llama_tensors(m); !s) return s.error();

    const HParams& hp = m.hp;
    const int T = static_cast<int>(tokens.size());
    if (T == 0) return usage_error("empty token sequence");
    if (static_cast<uint32_t>(T) > hp.max_seq)
        return resource_error("sequence length " + std::to_string(T) +
                              " exceeds context " + std::to_string(hp.max_seq));

    const int dim = static_cast<int>(hp.dim);
    const int hd = static_cast<int>(hp.head_dim);
    const int nH = static_cast<int>(hp.n_heads);
    const int nKV = static_cast<int>(hp.n_kv_heads);
    const int qd = nH * hd;
    const int kvd = nKV * hd;
    const int hidden = static_cast<int>(hp.hidden_dim);
    const int vocab = static_cast<int>(hp.vocab_size);
    const int group = nH / nKV;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float eps = hp.rms_eps;
    const float theta = hp.rope_theta;

    // This reference path is F32-only; quantized models run through Runtime.
    // Tied-embedding models reuse token_embd for the output projection.
    const Tensor* embt = m.find("token_embd.weight");
    const Tensor* owt = m.find("output.weight");
    if (!owt) owt = embt;
    if (!embt || embt->type != DType::F32 || owt->type != DType::F32)
        return format_error("forward_prefill requires an F32 model");

    // --- embedding (Section 3, step 2) ---
    const float* emb = embt->data;
    std::vector<float> x(static_cast<size_t>(T) * dim);
    for (int t = 0; t < T; ++t) {
        const int32_t id = tokens[t];
        if (id < 0 || static_cast<uint32_t>(id) >= hp.vocab_size)
            return internal_error("token id out of range: " + std::to_string(id));
        std::memcpy(&x[static_cast<size_t>(t) * dim], emb + static_cast<int64_t>(id) * dim,
                    sizeof(float) * dim);
    }
    capture_last(cap, "embed", x.data(), T, dim);

    // --- scratch (Phase 2 uses locals; arena optimization is Phase 4) ---
    std::vector<float> xn(static_cast<size_t>(T) * dim);
    std::vector<float> q(static_cast<size_t>(T) * qd);
    std::vector<float> k(static_cast<size_t>(T) * kvd);
    std::vector<float> v(static_cast<size_t>(T) * kvd);
    std::vector<float> attn(static_cast<size_t>(T) * qd);
    std::vector<float> scores(static_cast<size_t>(T));
    std::vector<float> gate(hidden), up(hidden), tmp(dim);

    for (uint32_t L = 0; L < hp.n_layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        const float* an = ptr(m, p + "attn_norm.weight");
        const float* wq = ptr(m, p + "attn_q.weight");
        const float* wk = ptr(m, p + "attn_k.weight");
        const float* wv = ptr(m, p + "attn_v.weight");
        const float* wo = ptr(m, p + "attn_output.weight");

        // attention pre-norm + Q/K/V projections
        for (int t = 0; t < T; ++t) {
            rmsnorm(&x[static_cast<size_t>(t) * dim], an, &xn[static_cast<size_t>(t) * dim], dim, eps);
            matvec(wq, &xn[static_cast<size_t>(t) * dim], &q[static_cast<size_t>(t) * qd], qd, dim);
            matvec(wk, &xn[static_cast<size_t>(t) * dim], &k[static_cast<size_t>(t) * kvd], kvd, dim);
            matvec(wv, &xn[static_cast<size_t>(t) * dim], &v[static_cast<size_t>(t) * kvd], kvd, dim);
        }
        // RoPE on Q and K, per head
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < nH; ++h)
                rope_inplace(&q[static_cast<size_t>(t) * qd + h * hd], t, hd, theta);
            for (int h = 0; h < nKV; ++h)
                rope_inplace(&k[static_cast<size_t>(t) * kvd + h * hd], t, hd, theta);
        }
        // causal self-attention with GQA
        for (int h = 0; h < nH; ++h) {
            const int kvh = h / group;
            for (int t = 0; t < T; ++t) {
                const float* qh = &q[static_cast<size_t>(t) * qd + h * hd];
                for (int s = 0; s <= t; ++s) {
                    const float* ks = &k[static_cast<size_t>(s) * kvd + kvh * hd];
                    scores[s] = dot_scalar(qh, ks, hd) * scale;
                }
                softmax_inplace(scores.data(), t + 1);
                float* outp = &attn[static_cast<size_t>(t) * qd + h * hd];
                for (int d = 0; d < hd; ++d) outp[d] = 0.0f;
                for (int s = 0; s <= t; ++s) {
                    const float* vs = &v[static_cast<size_t>(s) * kvd + kvh * hd];
                    const float w = scores[s];
                    for (int d = 0; d < hd; ++d) outp[d] += w * vs[d];
                }
            }
        }
        // output projection + residual
        for (int t = 0; t < T; ++t) {
            matvec(wo, &attn[static_cast<size_t>(t) * qd], tmp.data(), dim, qd);
            for (int d = 0; d < dim; ++d) x[static_cast<size_t>(t) * dim + d] += tmp[d];
        }

        // --- FFN (SwiGLU) ---
        const float* fn = ptr(m, p + "ffn_norm.weight");
        const float* wg = ptr(m, p + "ffn_gate.weight");
        const float* wu = ptr(m, p + "ffn_up.weight");
        const float* wd = ptr(m, p + "ffn_down.weight");
        for (int t = 0; t < T; ++t) {
            rmsnorm(&x[static_cast<size_t>(t) * dim], fn, &xn[static_cast<size_t>(t) * dim], dim, eps);
            matvec(wg, &xn[static_cast<size_t>(t) * dim], gate.data(), hidden, dim);
            matvec(wu, &xn[static_cast<size_t>(t) * dim], up.data(), hidden, dim);
            for (int j = 0; j < hidden; ++j) gate[j] = silu(gate[j]) * up[j];
            matvec(wd, gate.data(), tmp.data(), dim, hidden);
            for (int d = 0; d < dim; ++d) x[static_cast<size_t>(t) * dim + d] += tmp[d];
        }
        capture_last(cap, ("layer" + std::to_string(L)).c_str(), x.data(), T, dim);
    }

    // --- final norm + projection at last position (Section 3, step 4) ---
    const float* on = ptr(m, "output_norm.weight");
    std::vector<float> xf(dim);
    rmsnorm(&x[static_cast<size_t>(T - 1) * dim], on, xf.data(), dim, eps);
    if (cap) cap->vecs["final_norm"] = xf;

    const float* ow = owt->data;
    std::vector<float> logits(vocab);
    matvec(ow, xf.data(), logits.data(), vocab, dim);

    // NaN/Inf detection (ADR-023): a non-finite logit means the run is wrong.
    if (!all_finite(logits.data(), vocab))
        return internal_error("non-finite logits");
    return Result<std::vector<float>>(std::move(logits));
}

}  // namespace engine
