#include "engine/generate.h"
#include "engine/model.h"
#include "engine/quant.h"
#include "engine/runtime.h"
#include "engine/sampler.h"
#include "test_framework.h"
#include "ref_data.h"

#include <cmath>
#include <cstring>
#include <fstream>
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

std::vector<float> prefill_logits(const std::string& model_file,
                                  const std::vector<int32_t>& prompt) {
    auto mr = load_lem(std::string(MODEL_DIR) + "/" + model_file);
    Model m = std::move(mr.value());
    auto rt = Runtime::create(m, m.hp.max_seq);
    return std::move(rt.value().prefill(prompt).value());
}

// fp16 bit patterns we use as scales.
constexpr uint16_t kHalfOne = 0x3C00;  // 1.0
constexpr uint16_t kHalfHalf = 0x3800; // 0.5

}  // namespace

TEST(quant_fp16_conversion) {
    CHECK_CLOSE(fp16_to_f32(kHalfOne), 1.0, 1e-6);
    CHECK_CLOSE(fp16_to_f32(kHalfHalf), 0.5, 1e-6);
    CHECK_CLOSE(fp16_to_f32(0x0000), 0.0, 1e-6);
}

TEST(quant_q8_kernel) {
    // One 32-value block, scale 0.5, q[j] = (j%7)-3.
    std::vector<uint8_t> blk(Q8_0_BLOCK_BYTES);
    std::memcpy(blk.data(), &kHalfHalf, 2);
    std::vector<float> x(QK), expect_terms(QK);
    double expect = 0.0;
    for (int j = 0; j < QK; ++j) {
        int8_t q = static_cast<int8_t>((j % 7) - 3);
        std::memcpy(blk.data() + 2 + j, &q, 1);
        x[j] = 0.1f * static_cast<float>(j) - 1.0f;
        expect += (static_cast<double>(q) * 0.5) * x[j];
    }
    float got = dot_q8_0(blk.data(), x.data(), QK);
    CHECK_CLOSE(got, expect, 1e-4);
}

TEST(quant_q4_kernel) {
    // One block, scale 1.0; value i = (nibble-8). Set low nibble=9 (=>+1),
    // high nibble=7 (=>-1) for every packed byte.
    std::vector<uint8_t> blk(Q4_0_BLOCK_BYTES);
    std::memcpy(blk.data(), &kHalfOne, 2);
    for (int i = 0; i < QK / 2; ++i)
        blk[2 + i] = static_cast<uint8_t>(0x09 | (0x07 << 4));
    std::vector<float> x(QK, 1.0f);
    // values: first 16 are +1, next 16 are -1; sum with x=1 -> 0.
    float got = dot_q4_0(blk.data(), x.data(), QK);
    CHECK_CLOSE(got, 0.0, 1e-5);
}

TEST(quant_q8_close_to_reference) {
    refdata::Reference ref;
    CHECK(refdata::load(std::string(MODEL_DIR) + "/reference.bin", ref));
    auto logits = prefill_logits("tiny.q8.lem", ref.prompt);
    CHECK(logits.size() == ref.logits.size());
    double cs = cosine(logits, ref.logits);
    // Q8_0 is near-lossless.
    CHECK(cs > 0.999);
}

TEST(quant_q4_close_to_reference) {
    refdata::Reference ref;
    CHECK(refdata::load(std::string(MODEL_DIR) + "/reference.bin", ref));
    auto logits = prefill_logits("tiny.q4.lem", ref.prompt);
    CHECK(logits.size() == ref.logits.size());
    for (float v : logits) CHECK(std::isfinite(v));
    double cs = cosine(logits, ref.logits);
    // Q4_0 is lossy but must stay well-correlated (coherent output).
    CHECK(cs > 0.95);
}

TEST(quant_q8_generation_coherent) {
    auto mr = load_lem(std::string(MODEL_DIR) + "/tiny.q8.lem");
    Model m = std::move(mr.value());
    auto rt = Runtime::create(m, m.hp.max_seq);
    SamplerConfig sc;
    sc.greedy = true;
    Sampler s(sc);
    auto gr = generate(rt.value(), s, {256, 72, 101, 108, 108, 111}, 24);
    CHECK(gr.ok());
    CHECK(gr.value().tokens.size() == 24);
    for (int32_t t : gr.value().tokens)
        CHECK(t >= 0 && static_cast<uint32_t>(t) < m.hp.vocab_size);
}

TEST(quant_loader_rejects_bad_block_length) {
    // Hand-build a LEM with one Q8_0 tensor whose row length (40) is not a
    // multiple of the 32-block: must be a Format error, not an OOB read.
    auto put = [](std::vector<uint8_t>& b, const void* p, size_t n) {
        const uint8_t* s = static_cast<const uint8_t*>(p);
        b.insert(b.end(), s, s + n);
    };
    auto u32 = [&](std::vector<uint8_t>& b, uint32_t v) { put(b, &v, 4); };
    auto i32v = [&](std::vector<uint8_t>& b, int32_t v) { put(b, &v, 4); };
    auto u64 = [&](std::vector<uint8_t>& b, uint64_t v) { put(b, &v, 8); };
    auto f32v = [&](std::vector<uint8_t>& b, float v) { put(b, &v, 4); };

    std::vector<uint8_t> f;
    put(f, "LEM1", 4);
    u32(f, 1);           // version
    u32(f, 1);           // n_layers
    u32(f, 4);           // dim
    u32(f, 2);           // n_heads
    u32(f, 1);           // n_kv_heads
    u32(f, 2);           // head_dim
    u32(f, 32);          // hidden_dim
    u32(f, 10);          // vocab
    u32(f, 16);          // max_seq
    i32v(f, 0);
    i32v(f, 1);
    f32v(f, 10000.0f);
    f32v(f, 1e-5f);
    u32(f, 1);           // n_tensors
    const char* name = "q";
    u32(f, 1);
    put(f, name, 1);
    u32(f, 1);           // dtype Q8_0
    u32(f, 2);           // ndim
    u32(f, 1);           // shape[0] = out
    u32(f, 40);          // shape[1] = in = 40  (NOT a multiple of 32)
    u64(f, 256);         // offset
    u64(f, 1);           // nbytes (irrelevant; block check fires first)

    std::string path = "tmp_badblock.lem";
    {
        std::ofstream o(path, std::ios::binary);
        o.write(reinterpret_cast<const char*>(f.data()),
                static_cast<std::streamsize>(f.size()));
    }
    auto r = load_lem(path);
    std::remove(path.c_str());
    CHECK(!r.ok());
    CHECK(r.error().kind == ErrorKind::Format);
}
