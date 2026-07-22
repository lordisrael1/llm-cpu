#include "engine/model.h"
#include "test_framework.h"
#include "ref_data.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace engine;

#ifndef MODEL_DIR
#define MODEL_DIR "."
#endif

namespace {

// Minimal LEM1 serializer mirroring tools/fmt.py, so tests can craft both valid
// and malicious files deterministically.
struct Lem {
    std::vector<uint8_t> b;
    void u32(uint32_t v) { push(&v, 4); }
    void i32(int32_t v) { push(&v, 4); }
    void u64(uint64_t v) { push(&v, 8); }
    void f32(float v) { push(&v, 4); }
    void raw(const void* p, size_t n) { push(p, n); }
    void push(const void* p, size_t n) {
        const uint8_t* s = static_cast<const uint8_t*>(p);
        b.insert(b.end(), s, s + n);
    }
};

// A well-formed single-tensor file, then callers mutate to create defects.
// hp geometry is internally consistent by default.
Lem make_valid_single() {
    Lem f;
    f.raw("LEM1", 4);
    f.u32(1);            // version
    f.u32(1);            // n_layers
    f.u32(4);            // dim
    f.u32(2);            // n_heads
    f.u32(1);            // n_kv_heads
    f.u32(2);            // head_dim (n_heads*head_dim == dim)
    f.u32(8);            // hidden_dim
    f.u32(10);           // vocab_size
    f.u32(16);           // max_seq
    f.i32(0);            // bos
    f.i32(1);            // eos
    f.f32(10000.0f);     // rope_theta
    f.f32(1e-5f);        // rms_eps
    f.u32(1);            // n_tensors
    // one tensor: name="w", F32, shape [2,4] -> 8 elems -> 32 bytes
    const char* name = "w";
    f.u32(1); f.raw(name, 1);
    f.u32(0);            // dtype F32
    f.u32(2);            // ndim
    f.u32(2); f.u32(4);  // shape
    uint64_t data_off = 0;  // patched below
    size_t off_pos = f.b.size();
    f.u64(0);            // offset placeholder
    f.u64(32);           // nbytes
    // align data to 32
    while (f.b.size() % 32 != 0) f.b.push_back(0);
    data_off = f.b.size();
    std::memcpy(f.b.data() + off_pos, &data_off, 8);
    for (int i = 0; i < 8; ++i) f.f32(1.0f);
    return f;
}

std::string write_temp(const std::vector<uint8_t>& bytes, const char* tag) {
    std::string path = std::string("tmp_loader_") + tag + ".lem";
    std::ofstream fp(path, std::ios::binary | std::ios::trunc);
    if (fp && !bytes.empty())
        fp.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    return path;
}

bool load_is_format_error(const std::vector<uint8_t>& bytes, const char* tag) {
    std::string path = write_temp(bytes, tag);
    auto r = load_lem(path);
    bool ok = !r.ok() && r.error().kind == ErrorKind::Format;
    std::remove(path.c_str());
    return ok;
}

}  // namespace

TEST(loader_reads_real_model) {
    auto r = load_lem(std::string(MODEL_DIR) + "/tiny.lem");
    CHECK(r.ok());
    const Model& m = r.value();
    CHECK(m.hp.dim == 64);
    CHECK(m.hp.n_layers == 2);
    CHECK(m.hp.n_heads == 4);
    CHECK(m.hp.n_kv_heads == 2);
    CHECK(m.hp.head_dim == 16);
    CHECK(m.hp.vocab_size == 288);
    CHECK(m.tensor_count() == 21);
    CHECK(m.find("token_embd.weight") != nullptr);
    auto s = validate_llama_tensors(m);
    CHECK(s.ok());
}

TEST(loader_hparams_match_reference) {
    refdata::Reference ref;
    CHECK(refdata::load(std::string(MODEL_DIR) + "/reference.bin", ref));
    auto r = load_lem(std::string(MODEL_DIR) + "/tiny.lem");
    CHECK(r.ok());
    const HParams& hp = r.value().hp;
    CHECK(hp.dim == ref.dim);
    CHECK(hp.vocab_size == ref.vocab_size);
    CHECK(hp.n_kv_heads == ref.n_kv_heads);
}

TEST(loader_valid_synthetic_ok) {
    Lem f = make_valid_single();
    std::string path = write_temp(f.b, "ok");
    auto r = load_lem(path);
    std::remove(path.c_str());
    CHECK(r.ok());
}

TEST(loader_rejects_bad_magic) {
    Lem f = make_valid_single();
    f.b[0] = 'X';
    CHECK(load_is_format_error(f.b, "magic"));
}

TEST(loader_rejects_bad_version) {
    Lem f = make_valid_single();
    uint32_t bad = 999;
    std::memcpy(f.b.data() + 4, &bad, 4);
    CHECK(load_is_format_error(f.b, "version"));
}

TEST(loader_rejects_truncated_header) {
    Lem f = make_valid_single();
    f.b.resize(10);  // cut mid-header
    CHECK(load_is_format_error(f.b, "trunc"));
}

TEST(loader_rejects_empty_file) {
    std::vector<uint8_t> empty;
    // Empty file: open succeeds, header read fails -> Format (not a crash).
    CHECK(load_is_format_error(empty, "empty"));
}

TEST(loader_rejects_bad_geometry) {
    // Set head_dim so n_heads*head_dim != dim. Offsets of fields (see layout):
    // magic(4)+ver(4)+n_layers(4)+dim(4)+n_heads(4)+n_kv_heads(4) -> head_dim @ 24
    Lem f = make_valid_single();
    uint32_t bad_hd = 7;
    std::memcpy(f.b.data() + 24, &bad_hd, 4);
    CHECK(load_is_format_error(f.b, "geom"));
}

TEST(loader_rejects_oob_offset) {
    // Point the tensor's data offset far past EOF; loader must reject, not read.
    Lem f = make_valid_single();
    // Find the u64 offset we wrote: search is fragile, so rebuild knowledge:
    // header up to n_tensors, then name_len(4)+name(1)+dtype(4)+ndim(4)+shape(8)
    // then offset u64. Compute that position.
    size_t pos = 4 + 4 + 32 + 8 + 8 + 4;  // through n_tensors
    pos += 4 + 1 + 4 + 4 + 8;             // name_len,name,dtype,ndim,shape[2]
    uint64_t huge = 0xFFFFFFF0ull;
    std::memcpy(f.b.data() + pos, &huge, 8);
    CHECK(load_is_format_error(f.b, "oob"));
}

TEST(loader_rejects_shape_size_mismatch) {
    // Change nbytes so it no longer equals numel*4.
    Lem f = make_valid_single();
    size_t pos = 4 + 4 + 32 + 8 + 8 + 4;
    pos += 4 + 1 + 4 + 4 + 8 + 8;  // ... + offset u64 -> now at nbytes u64
    uint64_t wrong = 999;
    std::memcpy(f.b.data() + pos, &wrong, 8);
    CHECK(load_is_format_error(f.b, "size"));
}
