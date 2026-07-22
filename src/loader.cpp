#include "engine/model.h"

#include <cstring>
#include <fstream>

#include "engine/checked.h"
#include "engine/quant.h"

namespace engine {
namespace {

// Format identity + sane caps (Section 21). A file exceeding any cap is
// malicious, not ambitious.
constexpr uint8_t kMagic[4] = {'L', 'E', 'M', '1'};
constexpr uint32_t kVersion = 1;
constexpr uint32_t kMaxTensors = 4096;
constexpr uint32_t kMaxNameLen = 256;
constexpr uint32_t kMaxNdim = 4;
constexpr uint32_t kMaxDim = 1u << 28;       // per-axis element cap
constexpr uint32_t kMaxLayers = 512;
constexpr uint32_t kMaxSeqCap = 1u << 20;

// Sequential, bounds-checked reader over the file bytes. Every read verifies
// room BEFORE touching memory; failure is fail-closed (ADR-023).
class Reader {
public:
    Reader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    bool take(void* dst, size_t n) {
        if (n > size_ - pos_ || pos_ > size_) return false;
        std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
        return true;
    }
    bool u32(uint32_t* v) { return take(v, 4); }
    bool i32(int32_t* v) { return take(v, 4); }
    bool u64(uint64_t* v) { return take(v, 8); }
    bool f32(float* v) { return take(v, 4); }

    size_t pos() const { return pos_; }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
};

Error fmt(std::string m) { return format_error(std::move(m)); }

}  // namespace

static Result<Model> parse_lem(Model model) {
    const uint8_t* base = model.base();
    const size_t file_size = model.size();
    Reader r(base, file_size);

    // --- identity first (Section 21) ---
    uint8_t magic[4];
    if (!r.take(magic, 4)) return fmt("file too small for header");
    if (std::memcmp(magic, kMagic, 4) != 0) return fmt("bad magic (not LEM1)");
    uint32_t version = 0;
    if (!r.u32(&version)) return fmt("truncated header (version)");
    if (version != kVersion)
        return fmt("unsupported version " + std::to_string(version));

    HParams hp;
    if (!(r.u32(&hp.n_layers) && r.u32(&hp.dim) && r.u32(&hp.n_heads) &&
          r.u32(&hp.n_kv_heads) && r.u32(&hp.head_dim) && r.u32(&hp.hidden_dim) &&
          r.u32(&hp.vocab_size) && r.u32(&hp.max_seq) && r.i32(&hp.bos_id) &&
          r.i32(&hp.eos_id) && r.f32(&hp.rope_theta) && r.f32(&hp.rms_eps))) {
        return fmt("truncated header (hyperparameters)");
    }

    // --- semantic ranges: reject impossible geometry early (Section 21) ---
    if (hp.n_layers == 0 || hp.n_layers > kMaxLayers)
        return fmt("field 'n_layers' out of range: " + std::to_string(hp.n_layers));
    if (hp.dim == 0) return fmt("field 'dim' is zero");
    if (hp.n_heads == 0) return fmt("field 'n_heads' is zero");
    if (hp.n_kv_heads == 0) return fmt("field 'n_kv_heads' is zero");
    if (hp.n_kv_heads > hp.n_heads || hp.n_heads % hp.n_kv_heads != 0)
        return fmt("field 'n_kv_heads' must divide 'n_heads'");
    if (hp.head_dim == 0 || (hp.head_dim % 2) != 0)
        return fmt("field 'head_dim' must be nonzero and even (RoPE)");
    uint64_t heads_x_hd = 0;
    if (!checked_mul(hp.n_heads, hp.head_dim, &heads_x_hd) || heads_x_hd != hp.dim)
        return fmt("n_heads*head_dim must equal dim");
    if (hp.hidden_dim == 0) return fmt("field 'hidden_dim' is zero");
    if (hp.vocab_size == 0) return fmt("field 'vocab_size' is zero");
    if (hp.max_seq == 0 || hp.max_seq > kMaxSeqCap)
        return fmt("field 'max_seq' out of range: " + std::to_string(hp.max_seq));

    // --- tensor table ---
    uint32_t n_tensors = 0;
    if (!r.u32(&n_tensors)) return fmt("truncated header (n_tensors)");
    if (n_tensors > kMaxTensors)
        return fmt("tensor count too large: " + std::to_string(n_tensors));

    for (uint32_t t = 0; t < n_tensors; ++t) {
        uint32_t name_len = 0;
        if (!r.u32(&name_len)) return fmt("truncated tensor table (name_len)");
        if (name_len == 0 || name_len > kMaxNameLen)
            return fmt("tensor name length out of range");
        std::string name(name_len, '\0');
        if (!r.take(name.data(), name_len))
            return fmt("truncated tensor table (name)");

        uint32_t dtype = 0, ndim = 0;
        if (!r.u32(&dtype)) return fmt("truncated tensor '" + name + "' (dtype)");
        DType dt;
        int block_bytes = 0;  // 0 = dense F32
        switch (dtype) {
            case 0: dt = DType::F32; break;
            case 1: dt = DType::Q8_0; block_bytes = Q8_0_BLOCK_BYTES; break;
            case 2: dt = DType::Q4_0; block_bytes = Q4_0_BLOCK_BYTES; break;
            case 3: dt = DType::Q8_0F; block_bytes = Q8_0F_BLOCK_BYTES; break;
            default:
                return fmt("tensor '" + name + "': unsupported dtype " +
                           std::to_string(dtype));
        }
        if (!r.u32(&ndim)) return fmt("truncated tensor '" + name + "' (ndim)");
        if (ndim == 0 || ndim > kMaxNdim)
            return fmt("tensor '" + name + "': ndim out of range");

        int64_t shape[4] = {1, 1, 1, 1};
        uint64_t numel = 1;
        for (uint32_t d = 0; d < ndim; ++d) {
            uint32_t s = 0;
            if (!r.u32(&s)) return fmt("truncated tensor '" + name + "' (shape)");
            if (s == 0 || s > kMaxDim)
                return fmt("tensor '" + name + "': dim out of range");
            shape[d] = static_cast<int64_t>(s);
            if (!checked_mul(numel, s, &numel))
                return fmt("tensor '" + name + "': element count overflow");
        }

        uint64_t offset = 0, nbytes = 0;
        if (!r.u64(&offset) || !r.u64(&nbytes))
            return fmt("truncated tensor '" + name + "' (offset/nbytes)");

        // Cross-validate declared bytes against shape (Section 21).
        uint64_t expect = 0;
        if (block_bytes == 0) {
            if (!checked_mul(numel, 4u, &expect))  // F32 = 4 bytes
                return fmt("tensor '" + name + "': byte size overflow");
        } else {
            // Block-quantized: the row length (last dim) must be a whole number
            // of blocks, or dequant would read out of bounds (Phase 7 gate).
            const int64_t row = shape[ndim - 1];
            if (row % QK != 0)
                return fmt("tensor '" + name + "': row length " +
                           std::to_string(row) + " not a multiple of block " +
                           std::to_string(QK));
            uint64_t nblocks = numel / static_cast<uint64_t>(QK);
            if (!checked_mul(nblocks, static_cast<uint64_t>(block_bytes), &expect))
                return fmt("tensor '" + name + "': byte size overflow");
        }
        if (expect != nbytes)
            return fmt("tensor '" + name + "': shape/size mismatch");

        // Alignment before we form a typed pointer into the mapping (Section 21).
        const uint64_t align = (block_bytes == 0) ? 4u : 2u;
        if ((offset % align) != 0)
            return fmt("tensor '" + name + "': misaligned offset");

        // Bounds: offset + nbytes must lie within the file.
        uint64_t end = 0;
        if (!checked_add(offset, nbytes, &end) || end > file_size)
            return fmt("tensor '" + name + "': data out of bounds");

        Tensor tv;
        tv.type = dt;
        if (block_bytes == 0)
            tv.data = reinterpret_cast<const float*>(base + offset);
        else
            tv.qbytes = base + offset;
        tv.ndim = static_cast<int>(ndim);
        for (int d = 0; d < 4; ++d) tv.shape[d] = shape[d];

        if (!model.tensors().emplace(name, tv).second)
            return fmt("duplicate tensor name '" + name + "'");
    }

    model.hp = hp;
    return Result<Model>(std::move(model));
}

Result<Model> load_lem(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return file_error("cannot open model file: " + path);
    std::streamsize size = f.tellg();
    if (size < 0) return file_error("cannot size model file: " + path);
    f.seekg(0, std::ios::beg);

    Model model;
    model.storage().resize(static_cast<size_t>(size));
    if (size > 0 &&
        !f.read(reinterpret_cast<char*>(model.storage().data()), size)) {
        return file_error("short read on model file: " + path);
    }
    return parse_lem(std::move(model));
}

Result<Model> load_lem_from_bytes(std::vector<uint8_t> bytes) {
    Model model;
    model.storage() = std::move(bytes);
    return parse_lem(std::move(model));
}

Status validate_llama_tensors(const Model& m) {
    const HParams& hp = m.hp;
    auto require = [&](const std::string& name, int64_t r0, int64_t c0) -> Status {
        const Tensor* t = m.find(name);
        if (!t) return format_error("missing tensor '" + name + "'");
        int64_t r = t->ndim >= 2 ? t->shape[0] : t->shape[0];
        int64_t c = t->ndim >= 2 ? t->shape[1] : 1;
        if (r != r0 || c != c0)
            return format_error("tensor '" + name + "' has wrong shape");
        return Status::ok_status();
    };
    const int64_t dim = hp.dim;
    const int64_t vocab = hp.vocab_size;
    const int64_t qd = static_cast<int64_t>(hp.n_heads) * hp.head_dim;
    const int64_t kvd = static_cast<int64_t>(hp.n_kv_heads) * hp.head_dim;
    const int64_t hidden = hp.hidden_dim;

    if (auto s = require("token_embd.weight", vocab, dim); !s) return s;
    // output.weight is optional: many models tie it to the token embedding.
    if (m.find("output.weight")) {
        if (auto s = require("output.weight", vocab, dim); !s) return s;
    }
    {
        const Tensor* t = m.find("output_norm.weight");
        if (!t || t->numel() != dim)
            return format_error("tensor 'output_norm.weight' missing/wrong");
    }
    for (uint32_t i = 0; i < hp.n_layers; ++i) {
        std::string p = "blk." + std::to_string(i) + ".";
        auto vec = [&](const std::string& n) -> Status {
            const Tensor* t = m.find(n);
            if (!t || t->numel() != dim)
                return format_error("tensor '" + n + "' missing/wrong");
            return Status::ok_status();
        };
        if (auto s = vec(p + "attn_norm.weight"); !s) return s;
        if (auto s = vec(p + "ffn_norm.weight"); !s) return s;
        if (auto s = require(p + "attn_q.weight", qd, dim); !s) return s;
        if (auto s = require(p + "attn_k.weight", kvd, dim); !s) return s;
        if (auto s = require(p + "attn_v.weight", kvd, dim); !s) return s;
        if (auto s = require(p + "attn_output.weight", dim, qd); !s) return s;
        if (auto s = require(p + "ffn_gate.weight", hidden, dim); !s) return s;
        if (auto s = require(p + "ffn_up.weight", hidden, dim); !s) return s;
        if (auto s = require(p + "ffn_down.weight", dim, hidden); !s) return s;
    }
    return Status::ok_status();
}

}  // namespace engine
