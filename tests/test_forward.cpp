#include "engine/forward.h"
#include "engine/model.h"
#include "test_framework.h"
#include "ref_data.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace engine;

#ifndef MODEL_DIR
#define MODEL_DIR "."
#endif

namespace {

double cosine(const std::vector<float>& a, const std::vector<double>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < b.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double max_abs_err(const std::vector<float>& a, const std::vector<double>& b) {
    double m = 0;
    for (size_t i = 0; i < b.size(); ++i)
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
    return m;
}

}  // namespace

TEST(forward_logits_match_reference) {
    refdata::Reference ref;
    CHECK(refdata::load(std::string(MODEL_DIR) + "/reference.bin", ref));
    auto mr = load_lem(std::string(MODEL_DIR) + "/tiny.lem");
    CHECK(mr.ok());

    ForwardCapture cap;
    auto lr = forward_prefill(mr.value(), ref.prompt, &cap);
    CHECK(lr.ok());
    const std::vector<float>& logits = lr.value();

    // Checkpoints must track the reference layer by layer (Section 18): finds
    // the first divergence if any.
    for (auto& kv : ref.checkpoints) {
        auto it = cap.vecs.find(kv.first);
        CHECK(it != cap.vecs.end());
        double cs = cosine(it->second, kv.second);
        CHECK_CLOSE(cs, 1.0, 1e-3);  // cosine sim > 0.999
    }

    // Final logits: greedy definition of a correct forward pass (ADR-014).
    CHECK(logits.size() == ref.logits.size());
    double cs = cosine(logits, ref.logits);
    CHECK_CLOSE(cs, 1.0, 1e-3);
    CHECK(max_abs_err(logits, ref.logits) < 1e-2);

    // argmax (the greedy token) must match exactly.
    int arg_cpp = 0;
    for (size_t i = 1; i < logits.size(); ++i)
        if (logits[i] > logits[arg_cpp]) arg_cpp = static_cast<int>(i);
    int arg_ref = 0;
    for (size_t i = 1; i < ref.logits.size(); ++i)
        if (ref.logits[i] > ref.logits[arg_ref]) arg_ref = static_cast<int>(i);
    CHECK(arg_cpp == arg_ref);
}

TEST(forward_rejects_out_of_range_token) {
    auto mr = load_lem(std::string(MODEL_DIR) + "/tiny.lem");
    CHECK(mr.ok());
    std::vector<int32_t> bad = {5, 999999};  // 999999 >= vocab
    auto lr = forward_prefill(mr.value(), bad);
    CHECK(!lr.ok());
    CHECK(lr.error().kind == ErrorKind::Internal);
}

TEST(forward_detects_nonfinite_logits) {
    // Poison a weight with infinity; the final NaN/Inf guard must fire (ADR-023)
    // instead of returning garbage logits. The storage buffer is mutable memory,
    // so writing through the (otherwise read-only) view is well-defined here.
    auto mr = load_lem(std::string(MODEL_DIR) + "/tiny.lem");
    CHECK(mr.ok());
    const Tensor* t = mr.value().find("output.weight");
    CHECK(t != nullptr);
    const_cast<float*>(t->data)[0] = std::numeric_limits<float>::infinity();

    auto lr = forward_prefill(mr.value(), {256, 72, 101});
    CHECK(!lr.ok());
    CHECK(lr.error().kind == ErrorKind::Internal);
}

TEST(forward_rejects_empty_sequence) {
    auto mr = load_lem(std::string(MODEL_DIR) + "/tiny.lem");
    CHECK(mr.ok());
    std::vector<int32_t> empty;
    auto lr = forward_prefill(mr.value(), empty);
    CHECK(!lr.ok());
    CHECK(lr.error().kind == ErrorKind::Usage);
}
