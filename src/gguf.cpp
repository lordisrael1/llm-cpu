// Hardened GGUF reader (ADR-020, Section 21). GGUF files come from the internet
// from unknown publishers, so every field is validated before use: identity
// first, checked arithmetic on all sizes, bounds-checked offsets, capped counts,
// cross-validated shapes, fail-closed on any violation. Supports the tensor
// types this engine runs (F32, Q8_0, Q4_0) and the llama.* metadata keys.
#include "engine/model.h"

#include <cstring>
#include <map>
#include <string>

#include "engine/checked.h"
#include "engine/quant.h"

namespace engine {
namespace {

// GGML tensor types we support.
constexpr uint32_t GGML_F32 = 0;
constexpr uint32_t GGML_F16 = 1;
constexpr uint32_t GGML_Q4_0 = 2;
constexpr uint32_t GGML_Q4_1 = 3;
constexpr uint32_t GGML_Q5_0 = 6;
constexpr uint32_t GGML_Q5_1 = 7;
constexpr uint32_t GGML_Q8_0 = 8;
constexpr uint32_t GGML_Q4_K = 12;
constexpr uint32_t GGML_Q5_K = 13;
constexpr uint32_t GGML_Q6_K = 14;

// GGUF metadata value types.
enum : uint32_t {
    GV_U8 = 0, GV_I8 = 1, GV_U16 = 2, GV_I16 = 3, GV_U32 = 4, GV_I32 = 5,
    GV_F32 = 6, GV_BOOL = 7, GV_STRING = 8, GV_ARRAY = 9, GV_U64 = 10,
    GV_I64 = 11, GV_F64 = 12,
};

// Sane caps (Section 21).
constexpr uint64_t kMaxTensors = 1u << 20;
constexpr uint64_t kMaxKV = 1u << 20;
constexpr uint64_t kMaxStr = 1u << 26;      // 64 MiB
constexpr uint64_t kMaxArray = 1u << 28;
constexpr uint32_t kMaxNdim = 4;
constexpr uint64_t kMaxDim = 1ull << 32;
constexpr uint32_t kMaxLayers = 512;
constexpr uint32_t kMaxSeqCap = 1u << 20;

class Reader {
public:
    Reader(const uint8_t* d, size_t n) : data_(d), size_(n) {}
    bool take(void* dst, size_t n) {
        if (pos_ > size_ || n > size_ - pos_) return false;
        std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
        return true;
    }
    bool u32(uint32_t* v) { return take(v, 4); }
    bool u64(uint64_t* v) { return take(v, 8); }
    bool skip(uint64_t n) {
        if (pos_ > size_ || n > size_ - pos_) return false;
        pos_ += static_cast<size_t>(n);
        return true;
    }
    size_t pos() const { return pos_; }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
};

Error fmt(std::string m) { return format_error("GGUF: " + std::move(m)); }

bool read_str(Reader& r, std::string* out) {
    uint64_t len = 0;
    if (!r.u64(&len)) return false;
    if (len > kMaxStr) return false;
    out->assign(static_cast<size_t>(len), '\0');
    return len == 0 || r.take(out->data(), static_cast<size_t>(len));
}

int scalar_size(uint32_t t) {
    switch (t) {
        case GV_U8: case GV_I8: case GV_BOOL: return 1;
        case GV_U16: case GV_I16: return 2;
        case GV_U32: case GV_I32: case GV_F32: return 4;
        case GV_U64: case GV_I64: case GV_F64: return 8;
        default: return 0;  // string/array handled separately
    }
}

struct Meta {
    std::map<std::string, uint64_t> u;
    std::map<std::string, double> f;
    std::map<std::string, std::string> s;
    std::vector<std::string> tokens;  // tokenizer.ggml.tokens
    std::vector<std::string> merges;  // tokenizer.ggml.merges
};

// Reads one value of type `vtype`, capturing scalars for `key`. Returns false on
// any malformation (truncation, bad type, oversized array).
bool read_value(Reader& r, uint32_t vtype, const std::string& key, Meta* meta) {
    if (vtype == GV_STRING) {
        std::string v;
        if (!read_str(r, &v)) return false;
        (*meta).s[key] = std::move(v);
        return true;
    }
    if (vtype == GV_ARRAY) {
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!r.u32(&elem_type) || !r.u64(&count)) return false;
        if (count > kMaxArray) return false;
        if (elem_type == GV_ARRAY) return false;  // arrays don't nest
        // Capture the tokenizer vocab and merge list; skip other arrays.
        std::vector<std::string>* sink = nullptr;
        if (key == "tokenizer.ggml.tokens") sink = &meta->tokens;
        else if (key == "tokenizer.ggml.merges") sink = &meta->merges;
        if (sink) sink->reserve(static_cast<size_t>(count));
        for (uint64_t i = 0; i < count; ++i) {
            if (elem_type == GV_STRING) {
                std::string tmp;
                if (!read_str(r, &tmp)) return false;
                if (sink) sink->push_back(std::move(tmp));
            } else {
                const int sz = scalar_size(elem_type);
                if (sz == 0) return false;
                if (!r.skip(static_cast<uint64_t>(sz))) return false;
            }
        }
        return true;
    }
    const int sz = scalar_size(vtype);
    if (sz == 0) return false;
    uint8_t buf[8] = {0};
    if (!r.take(buf, static_cast<size_t>(sz))) return false;
    // Capture integers and floats we may need.
    if (vtype == GV_U32) { uint32_t v; std::memcpy(&v, buf, 4); meta->u[key] = v; }
    else if (vtype == GV_I32) { int32_t v; std::memcpy(&v, buf, 4); meta->u[key] = static_cast<uint64_t>(static_cast<int64_t>(v)); }
    else if (vtype == GV_U64) { uint64_t v; std::memcpy(&v, buf, 8); meta->u[key] = v; }
    else if (vtype == GV_I64) { int64_t v; std::memcpy(&v, buf, 8); meta->u[key] = static_cast<uint64_t>(v); }
    else if (vtype == GV_U16) { uint16_t v; std::memcpy(&v, buf, 2); meta->u[key] = v; }
    else if (vtype == GV_F32) { float v; std::memcpy(&v, buf, 4); meta->f[key] = v; }
    else if (vtype == GV_F64) { double v; std::memcpy(&v, buf, 8); meta->f[key] = v; }
    return true;
}

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

struct TInfo {
    std::string name;
    uint32_t ndim;
    int64_t shape[4];   // engine order: [out, ..., in]  (ggml dims reversed)
    uint64_t dim0;      // ggml ne[0] = contiguous/in dim (block axis)
    uint64_t numel;
    uint32_t ggml_type;
    uint64_t rel_offset;
};

Result<Model> parse_gguf(Model model) {
    const uint8_t* base = model.base();
    const size_t file_size = model.size();
    Reader r(base, file_size);

    uint32_t magic = 0, version = 0;
    if (!r.u32(&magic)) return fmt("file too small");
    if (magic != 0x46554747u) return fmt("bad magic (not GGUF)");
    if (!r.u32(&version)) return fmt("truncated header (version)");
    if (version != 2 && version != 3)
        return fmt("unsupported version " + std::to_string(version));

    uint64_t tensor_count = 0, kv_count = 0;
    if (!r.u64(&tensor_count) || !r.u64(&kv_count))
        return fmt("truncated header (counts)");
    if (tensor_count > kMaxTensors) return fmt("tensor count too large");
    if (kv_count > kMaxKV) return fmt("metadata count too large");

    // --- metadata ---
    Meta meta;
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        if (!read_str(r, &key)) return fmt("truncated metadata key");
        uint32_t vtype = 0;
        if (!r.u32(&vtype)) return fmt("truncated metadata type");
        if (!read_value(r, vtype, key, &meta))
            return fmt("bad metadata value for '" + key + "'");
    }

    uint64_t alignment = 32;
    if (meta.u.count("general.alignment")) alignment = meta.u["general.alignment"];
    if (alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment > 65536)
        return fmt("bad general.alignment");

    // --- tensor infos ---
    std::vector<TInfo> infos;
    infos.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t t = 0; t < tensor_count; ++t) {
        TInfo ti;
        if (!read_str(r, &ti.name)) return fmt("truncated tensor name");
        if (ti.name.empty() || ti.name.size() > 256)
            return fmt("bad tensor name length");
        if (!r.u32(&ti.ndim)) return fmt("truncated tensor ndim");
        if (ti.ndim == 0 || ti.ndim > kMaxNdim)
            return fmt("tensor '" + ti.name + "': ndim out of range");
        uint64_t dims[4] = {1, 1, 1, 1};
        uint64_t numel = 1;
        for (uint32_t d = 0; d < ti.ndim; ++d) {
            if (!r.u64(&dims[d])) return fmt("truncated tensor dims");
            if (dims[d] == 0 || dims[d] > kMaxDim)
                return fmt("tensor '" + ti.name + "': dim out of range");
            if (!checked_mul(numel, dims[d], &numel))
                return fmt("tensor '" + ti.name + "': element count overflow");
        }
        ti.dim0 = dims[0];  // ggml contiguous dim = block axis / in-features
        ti.numel = numel;
        // engine order reverses ggml dims: shape[0]=out (ne[last]), ...,
        // shape[ndim-1]=in (ne[0]).
        for (uint32_t d = 0; d < 4; ++d) ti.shape[d] = 1;
        for (uint32_t d = 0; d < ti.ndim; ++d)
            ti.shape[d] = static_cast<int64_t>(dims[ti.ndim - 1 - d]);
        if (!r.u32(&ti.ggml_type)) return fmt("truncated tensor type");
        if (!r.u64(&ti.rel_offset)) return fmt("truncated tensor offset");
        infos.push_back(std::move(ti));
    }

    // Data section begins aligned after the tensor infos.
    const uint64_t data_start = align_up(r.pos(), alignment);
    if (data_start > file_size) return fmt("data section past end of file");

    // --- materialize tensors with full bounds checking ---
    for (const TInfo& ti : infos) {
        DType dt;
        uint64_t nbytes = 0;
        int align_req;
        if (ti.ggml_type == GGML_F32) {
            dt = DType::F32;
            if (!checked_mul(ti.numel, 4u, &nbytes))
                return fmt("tensor '" + ti.name + "': size overflow");
            align_req = 4;
        } else {
            // Block-quantized: pick (block size, bytes per block) per type.
            uint32_t block_size = 0, block_bytes = 0;
            if (ti.ggml_type == GGML_Q8_0) { dt = DType::Q8_0; block_size = QK; block_bytes = Q8_0_BLOCK_BYTES; }
            else if (ti.ggml_type == GGML_Q4_0) { dt = DType::Q4_0; block_size = QK; block_bytes = Q4_0_BLOCK_BYTES; }
            else if (ti.ggml_type == GGML_Q4_1) { dt = DType::Q4_1; block_size = QK; block_bytes = Q4_1_BLOCK_BYTES; }
            else if (ti.ggml_type == GGML_Q5_0) { dt = DType::Q5_0; block_size = QK; block_bytes = Q5_0_BLOCK_BYTES; }
            else if (ti.ggml_type == GGML_Q5_1) { dt = DType::Q5_1; block_size = QK; block_bytes = Q5_1_BLOCK_BYTES; }
            else if (ti.ggml_type == GGML_F16)  { dt = DType::F16;  block_size = 1;  block_bytes = 2; }
            else if (ti.ggml_type == GGML_Q6_K) { dt = DType::Q6_K; block_size = QK_K; block_bytes = Q6_K_BLOCK_BYTES; }
            else if (ti.ggml_type == GGML_Q4_K) { dt = DType::Q4_K; block_size = QK_K; block_bytes = Q4_K_BLOCK_BYTES; }
            else if (ti.ggml_type == GGML_Q5_K) { dt = DType::Q5_K; block_size = QK_K; block_bytes = Q5_K_BLOCK_BYTES; }
            else return fmt("tensor '" + ti.name + "': unsupported ggml type " +
                            std::to_string(ti.ggml_type));
            if (ti.dim0 % block_size != 0)
                return fmt("tensor '" + ti.name + "': dim0 not a multiple of " +
                           std::to_string(block_size));
            uint64_t nblocks = ti.numel / block_size;
            if (!checked_mul(nblocks, block_bytes, &nbytes))
                return fmt("tensor '" + ti.name + "': size overflow");
            align_req = 2;
        }

        uint64_t abs_off = 0, end = 0;
        if (!checked_add(data_start, ti.rel_offset, &abs_off))
            return fmt("tensor '" + ti.name + "': offset overflow");
        if (abs_off % static_cast<uint64_t>(align_req) != 0)
            return fmt("tensor '" + ti.name + "': misaligned offset");
        if (!checked_add(abs_off, nbytes, &end) || end > file_size)
            return fmt("tensor '" + ti.name + "': data out of bounds");

        Tensor tv;
        tv.type = dt;
        if (dt == DType::F32)
            tv.data = reinterpret_cast<const float*>(base + abs_off);
        else
            tv.qbytes = base + abs_off;
        tv.ndim = static_cast<int>(ti.ndim);
        for (int d = 0; d < 4; ++d) tv.shape[d] = ti.shape[d];
        if (!model.tensors().emplace(ti.name, tv).second)
            return fmt("duplicate tensor name '" + ti.name + "'");
    }

    // --- derive and validate hyperparameters ---
    std::string arch = "llama";
    if (meta.s.count("general.architecture")) arch = meta.s["general.architecture"];
    const std::string P = arch + ".";
    auto need_u = [&](const std::string& k, uint32_t* out) -> bool {
        auto it = meta.u.find(k);
        if (it == meta.u.end() || it->second > 0xFFFFFFFFull) return false;
        *out = static_cast<uint32_t>(it->second);
        return true;
    };

    HParams hp;
    if (!need_u(P + "embedding_length", &hp.dim))
        return fmt("missing '" + P + "embedding_length'");
    if (!need_u(P + "block_count", &hp.n_layers))
        return fmt("missing '" + P + "block_count'");
    if (!need_u(P + "attention.head_count", &hp.n_heads))
        return fmt("missing '" + P + "attention.head_count'");
    if (!need_u(P + "attention.head_count_kv", &hp.n_kv_heads))
        hp.n_kv_heads = hp.n_heads;
    if (!need_u(P + "feed_forward_length", &hp.hidden_dim))
        return fmt("missing '" + P + "feed_forward_length'");
    if (!need_u(P + "context_length", &hp.max_seq))
        return fmt("missing '" + P + "context_length'");
    hp.rms_eps = meta.f.count(P + "attention.layer_norm_rms_epsilon")
                     ? static_cast<float>(meta.f[P + "attention.layer_norm_rms_epsilon"])
                     : 1e-5f;
    hp.rope_theta = meta.f.count(P + "rope.freq_base")
                        ? static_cast<float>(meta.f[P + "rope.freq_base"])
                        : 10000.0f;
    hp.bos_id = meta.u.count("tokenizer.ggml.bos_token_id")
                    ? static_cast<int32_t>(meta.u["tokenizer.ggml.bos_token_id"]) : -1;
    hp.eos_id = meta.u.count("tokenizer.ggml.eos_token_id")
                    ? static_cast<int32_t>(meta.u["tokenizer.ggml.eos_token_id"]) : -1;

    // Geometry (Section 21): reject impossible shapes early.
    if (hp.n_layers == 0 || hp.n_layers > kMaxLayers) return fmt("bad block_count");
    if (hp.dim == 0 || hp.n_heads == 0 || hp.n_kv_heads == 0)
        return fmt("zero dim/head count");
    if (hp.n_kv_heads > hp.n_heads || hp.n_heads % hp.n_kv_heads != 0)
        return fmt("head_count_kv must divide head_count");
    if (hp.dim % hp.n_heads != 0) return fmt("dim not divisible by head_count");
    hp.head_dim = hp.dim / hp.n_heads;
    if ((hp.head_dim % 2) != 0) return fmt("head_dim must be even (RoPE)");
    if (hp.hidden_dim == 0) return fmt("zero feed_forward_length");
    if (hp.max_seq == 0 || hp.max_seq > kMaxSeqCap) return fmt("bad context_length");

    const Tensor* emb = model.find("token_embd.weight");
    if (!emb || emb->ndim < 2) return fmt("missing/invalid token_embd.weight");
    hp.vocab_size = static_cast<uint32_t>(emb->shape[0]);  // out = vocab
    if (hp.vocab_size == 0) return fmt("zero vocab size");

    model.hp = hp;
    if (auto s = validate_llama_tensors(model); !s) return s.error();

    // --- RoPE weight un-permutation (llama.cpp convention) ---
    // llama.cpp's GGUF converter permutes Q/K rows so its interleaved RoPE
    // matches HF's half-split RoPE. This engine uses half-split RoPE directly,
    // so we un-permute Q/K rows back to the HF layout on load. Permutation only
    // reorders whole rows, so it is dtype-agnostic (works on quantized blocks).
    if (arch == "llama") {
        auto row_bytes = [](const Tensor& t) -> size_t {
            const int64_t in = t.shape[t.ndim - 1];
            switch (t.type) {
                case DType::F32:   return static_cast<size_t>(in) * 4;
                case DType::Q8_0:  return static_cast<size_t>(in / QK) * Q8_0_BLOCK_BYTES;
                case DType::Q4_0:  return static_cast<size_t>(in / QK) * Q4_0_BLOCK_BYTES;
                case DType::Q8_0F: return static_cast<size_t>(in / QK) * Q8_0F_BLOCK_BYTES;
                case DType::Q6_K:  return static_cast<size_t>(in / QK_K) * Q6_K_BLOCK_BYTES;
                case DType::Q4_K:  return static_cast<size_t>(in / QK_K) * Q4_K_BLOCK_BYTES;
                case DType::Q5_K:  return static_cast<size_t>(in / QK_K) * Q5_K_BLOCK_BYTES;
                case DType::F16:   return static_cast<size_t>(in) * 2;
                case DType::Q4_1:  return static_cast<size_t>(in / QK) * Q4_1_BLOCK_BYTES;
                case DType::Q5_0:  return static_cast<size_t>(in / QK) * Q5_0_BLOCK_BYTES;
                case DType::Q5_1:  return static_cast<size_t>(in / QK) * Q5_1_BLOCK_BYTES;
            }
            return 0;
        };
        struct Job { std::string name; uint32_t n_head; };
        std::vector<Job> jobs;
        for (uint32_t L = 0; L < hp.n_layers; ++L) {
            std::string p = "blk." + std::to_string(L) + ".";
            jobs.push_back({p + "attn_q.weight", hp.n_heads});
            jobs.push_back({p + "attn_k.weight", hp.n_kv_heads});
        }
        // Reserve exact space so appends never reallocate (stable pointers).
        size_t total = 0;
        for (const Job& j : jobs) {
            const Tensor* t = model.find(j.name);
            total += static_cast<size_t>(t->shape[0]) * row_bytes(*t);
        }
        model.derived().reserve(total);

        const int head_dim = static_cast<int>(hp.head_dim);
        const int half = head_dim / 2;
        for (const Job& j : jobs) {
            Tensor& t = model.tensors().at(j.name);
            const size_t rb = row_bytes(t);
            const int64_t out = t.shape[0];
            const uint8_t* src = (t.type == DType::F32)
                                     ? reinterpret_cast<const uint8_t*>(t.data)
                                     : t.qbytes;
            const size_t off = model.derived().size();
            model.derived().resize(off + static_cast<size_t>(out) * rb);
            uint8_t* dst = model.derived().data() + off;
            for (uint32_t H = 0; H < j.n_head; ++H) {
                for (int h = 0; h < head_dim; ++h) {
                    const int a = h / half, b = h % half;
                    const int64_t src_row = static_cast<int64_t>(H) * head_dim + (2 * b + a);
                    const int64_t dst_row = static_cast<int64_t>(H) * head_dim + h;
                    std::memcpy(dst + dst_row * rb, src + src_row * rb, rb);
                }
            }
            if (t.type == DType::F32) {
                t.data = reinterpret_cast<const float*>(dst);
                t.qbytes = nullptr;
            } else {
                t.qbytes = dst;
                t.data = nullptr;
            }
        }
    }

    // Capture an embedded tokenizer, if the file carries one.
    if (!meta.tokens.empty()) {
        EmbeddedTokenizer et;
        et.model_type = meta.s.count("tokenizer.ggml.model")
                            ? meta.s["tokenizer.ggml.model"] : "";
        et.tokens = std::move(meta.tokens);
        et.merges = std::move(meta.merges);
        et.bos_id = hp.bos_id;
        et.eos_id = hp.eos_id;
        model.set_embedded_tokenizer(std::move(et));
    }
    return Result<Model>(std::move(model));
}

}  // namespace

Result<Model> load_gguf(const std::string& path) {
    auto mr = MappedFile::open(path);
    if (!mr) return mr.error();
    Model model;
    model.set_mapping(std::move(mr.value()));
    return parse_gguf(std::move(model));
}

Result<Model> load_gguf_from_bytes(std::vector<uint8_t> bytes) {
    Model model;
    model.storage() = std::move(bytes);
    return parse_gguf(std::move(model));
}

Result<Model> load_model(const std::string& path) {
    // Sniff the magic to pick a loader.
    auto mr = MappedFile::open(path);
    if (!mr) return mr.error();
    const MappedFile& mf = mr.value();
    if (mf.size() >= 4) {
        if (std::memcmp(mf.data(), "GGUF", 4) == 0) {
            Model model;
            model.set_mapping(std::move(mr.value()));
            return parse_gguf(std::move(model));
        }
        if (std::memcmp(mf.data(), "LEM1", 4) == 0) {
            // LEM path uses an owned buffer (loader mutability); re-read.
            return load_lem(path);
        }
    }
    return format_error("unrecognized model format: " + path);
}

}  // namespace engine
