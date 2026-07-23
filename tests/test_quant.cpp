#include "engine/bench.h"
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

TEST(quant_q8f_matches_q8_and_reference) {
    // The fp32-scale variant (ARMv9 paper) must be numerically ~equal to Q8_0
    // (same quantization, just a wider scale) and close to the F32 reference.
    refdata::Reference ref;
    CHECK(refdata::load(std::string(MODEL_DIR) + "/reference.bin", ref));
    auto logits = prefill_logits("tiny.q8f.lem", ref.prompt);
    CHECK(logits.size() == ref.logits.size());
    CHECK(cosine(logits, ref.logits) > 0.999);
}

TEST(quant_q8f_kernel) {
    // Build a block with fp32 scale 0.5 directly (no fp16 packing).
    std::vector<uint8_t> blk(Q8_0F_BLOCK_BYTES);
    float scale = 0.5f;
    std::memcpy(blk.data(), &scale, 4);
    std::vector<float> x(QK);
    double expect = 0.0;
    for (int j = 0; j < QK; ++j) {
        int8_t q = static_cast<int8_t>((j % 5) - 2);
        std::memcpy(blk.data() + 4 + j, &q, 1);
        x[j] = 0.05f * static_cast<float>(j) - 0.7f;
        expect += (static_cast<double>(q) * 0.5) * x[j];
    }
    CHECK_CLOSE(dot_q8_0f(blk.data(), x.data(), QK), expect, 1e-4);
}

TEST(quant_dequant_microbench) {
    // "Never optimize blindly" (paper ADR-2): profile the two dequant kernels.
    // On ARM Neoverse the fp16->fp32 FCVT dominates; removing it (Q8_0F) is a
    // big win. On x86 (F16C makes the conversion cheap) the gap is small -- we
    // REPORT the measured numbers rather than claim the paper's 23x on ARM.
    const int64_t n = 4096;            // 128 blocks
    const int64_t nblocks = n / QK;
    std::vector<uint8_t> q8(nblocks * Q8_0_BLOCK_BYTES);
    std::vector<uint8_t> q8f(nblocks * Q8_0F_BLOCK_BYTES);
    std::vector<float> x(n, 0.3f);
    for (int64_t b = 0; b < nblocks; ++b) {
        uint16_t h = 0x3C00;  // 1.0 in fp16
        std::memcpy(&q8[b * Q8_0_BLOCK_BYTES], &h, 2);
        float f = 1.0f;
        std::memcpy(&q8f[b * Q8_0F_BLOCK_BYTES], &f, 4);
        for (int j = 0; j < QK; ++j) {
            int8_t v = static_cast<int8_t>((j % 7) - 3);
            std::memcpy(&q8[b * Q8_0_BLOCK_BYTES + 2 + j], &v, 1);
            std::memcpy(&q8f[b * Q8_0F_BLOCK_BYTES + 4 + j], &v, 1);
        }
    }
    const int iters = 20000;
    volatile float sink = 0.0f;
    engine::Timer t1;
    for (int i = 0; i < iters; ++i) sink += dot_q8_0(q8.data(), x.data(), n);
    double ms_fp16 = t1.millis();
    engine::Timer t2;
    for (int i = 0; i < iters; ++i) sink += dot_q8_0f(q8f.data(), x.data(), n);
    double ms_fp32 = t2.millis();
    (void)sink;
    std::printf("        [dequant %d iters x %lld elems: Q8_0(fp16 scale)=%.1fms  "
                "Q8_0F(fp32 scale)=%.1fms  speedup=%.2fx]\n",
                iters, static_cast<long long>(n), ms_fp16, ms_fp32,
                ms_fp32 > 0 ? ms_fp16 / ms_fp32 : 0.0);
    CHECK(ms_fp16 > 0 && ms_fp32 > 0);  // both ran
}

TEST(quant_q6k_dequant_matches_reference) {
    // Read models/q6k_test.bin: n, original floats, then Q6_K bytes (encoded by
    // tools/export_q6k_test.py to the exact llama.cpp layout). The C++ dequant
    // must reconstruct the original closely (Q6_K is ~6.5-bit, near lossless).
    std::ifstream f(std::string(MODEL_DIR) + "/q6k_test.bin", std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());
    CHECK(buf.size() > 8);
    uint32_t n;
    std::memcpy(&n, buf.data(), 4);
    const float* orig = reinterpret_cast<const float*>(buf.data() + 4);
    const uint8_t* q6 = buf.data() + 4 + n * 4;

    std::vector<float> deq(n);
    dequant_q6_k(q6, deq.data(), n);

    // cosine similarity to the original row.
    double dot = 0, na = 0, nb = 0;
    for (uint32_t i = 0; i < n; ++i) {
        dot += deq[i] * orig[i];
        na += deq[i] * deq[i];
        nb += static_cast<double>(orig[i]) * orig[i];
    }
    double cs = dot / (std::sqrt(na) * std::sqrt(nb));
    CHECK_CLOSE(cs, 1.0, 1e-3);  // > 0.999

    // dot_q6_k must equal dequant-then-dot with an arbitrary vector.
    std::vector<float> x(n);
    for (uint32_t i = 0; i < n; ++i) x[i] = 0.01f * static_cast<float>(i % 13) - 0.05f;
    double manual = 0;
    for (uint32_t i = 0; i < n; ++i) manual += deq[i] * x[i];
    CHECK_CLOSE(dot_q6_k(q6, x.data(), n), manual, 1e-3);
}

// Shared body for the Q4_K/Q5_K vector tests: read models/<file> (written by
// tools/export_q6k_test.py in the exact llama.cpp layout), dequantize, check
// cosine vs the original floats, and check dot == dequant-then-dot.
static void check_k_quant_vector(const char* file, double cos_tol,
                                 void (*dequant)(const uint8_t*, float*, int64_t),
                                 float (*dotfn)(const uint8_t*, const float*, int64_t)) {
    std::ifstream f(std::string(MODEL_DIR) + "/" + file, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());
    CHECK(buf.size() > 8);
    uint32_t n;
    std::memcpy(&n, buf.data(), 4);
    const float* orig = reinterpret_cast<const float*>(buf.data() + 4);
    const uint8_t* q = buf.data() + 4 + n * 4;

    std::vector<float> deq(n);
    dequant(q, deq.data(), n);

    double dot = 0, na = 0, nb = 0;
    for (uint32_t i = 0; i < n; ++i) {
        dot += deq[i] * orig[i];
        na += deq[i] * deq[i];
        nb += static_cast<double>(orig[i]) * orig[i];
    }
    CHECK_CLOSE(dot / (std::sqrt(na) * std::sqrt(nb)), 1.0, cos_tol);

    std::vector<float> x(n);
    for (uint32_t i = 0; i < n; ++i) x[i] = 0.01f * static_cast<float>(i % 13) - 0.05f;
    double manual = 0;
    for (uint32_t i = 0; i < n; ++i) manual += deq[i] * x[i];
    CHECK_CLOSE(dotfn(q, x.data(), n), manual, 1e-3);
}

TEST(quant_q4k_dequant_matches_reference) {
    // Q4_K is 4-bit affine (scale+min per 32): coarser than Q6_K, so a looser
    // cosine bound (~0.996 predicted for N(0, 0.1) data).
    check_k_quant_vector("q4k_test.bin", 1e-2, dequant_q4_k, dot_q4_k);
}

TEST(quant_q5k_dequant_matches_reference) {
    check_k_quant_vector("q5k_test.bin", 3e-3, dequant_q5_k, dot_q5_k);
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
