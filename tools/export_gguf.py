"""Export the tiny model as real GGUF (v3), F32 and Q8_0 variants (Phase 8).

Follows the GGUF layout and ggml conventions so the engine's hardened reader
(src/gguf.cpp) -- and, in principle, llama.cpp -- can load it: ne[0] is the
contiguous/in dimension (engine [out,in] shape -> ggml dims reversed), block
quant along ne[0], llama.* metadata keys.

  python tools/export_gguf.py   -> models/tiny.f32.gguf, models/tiny.q8.gguf
"""

import os
import struct
import numpy as np

import fmt
import model as M
import quantize as Q

GGML_F32 = 0
GGML_Q8_0 = 8
GGML_Q4_0 = 2
ALIGN = 32


def gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_str(k, v):
    return gstr(k) + struct.pack("<I", 8) + gstr(v)


def kv_u32(k, v):
    return gstr(k) + struct.pack("<I", 4) + struct.pack("<I", v)


def kv_f32(k, v):
    return gstr(k) + struct.pack("<I", 6) + struct.pack("<f", v)


def align_up(x, a):
    return (x + a - 1) // a * a


def build_metadata(cfg):
    kvs = [
        kv_str("general.architecture", "llama"),
        kv_u32("general.alignment", ALIGN),
        kv_u32("llama.embedding_length", cfg.dim),
        kv_u32("llama.block_count", cfg.n_layers),
        kv_u32("llama.attention.head_count", cfg.n_heads),
        kv_u32("llama.attention.head_count_kv", cfg.n_kv_heads),
        kv_u32("llama.feed_forward_length", cfg.hidden_dim),
        kv_u32("llama.context_length", cfg.max_seq),
        kv_f32("llama.attention.layer_norm_rms_epsilon", cfg.rms_eps),
        kv_f32("llama.rope.freq_base", cfg.rope_theta),
        kv_u32("tokenizer.ggml.bos_token_id", cfg.bos_id),
        kv_u32("tokenizer.ggml.eos_token_id", cfg.eos_id),
    ]
    return b"".join(kvs), len(kvs)


def tensor_raw(name, arr, quantize):
    """Returns (ggml_type, dims_ggml_order, raw_bytes)."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    dims = list(reversed(list(arr.shape)))  # ggml order: ne[0] = in
    is_2d_weight = arr.ndim == 2
    if quantize and is_2d_weight and name != "token_embd.weight":
        raw = Q.quantize_tensor(arr, fmt.DTYPE_Q8_0)
        return GGML_Q8_0, dims, raw
    return GGML_F32, dims, arr.tobytes()


def write_gguf(path, cfg, W, quantize):
    meta_bytes, kv_count = build_metadata(cfg)
    names = M.tensor_names(cfg)

    tensors = []
    for name in names:
        ggml_type, dims, raw = tensor_raw(name, W[name], quantize)
        tensors.append([name, ggml_type, dims, raw])

    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + \
        struct.pack("<Q", kv_count)

    def info_len(name, dims):
        return len(gstr(name)) + 4 + 8 * len(dims) + 4 + 8

    infos_len = sum(info_len(t[0], t[2]) for t in tensors)
    data_start = align_up(len(header) + len(meta_bytes) + infos_len, ALIGN)

    # Assign aligned relative offsets.
    off = 0
    rels = []
    for t in tensors:
        off = align_up(off, ALIGN)
        rels.append(off)
        off += len(t[3])

    infos = bytearray()
    for (name, ggml_type, dims, raw), rel in zip(tensors, rels):
        infos += gstr(name)
        infos += struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", ggml_type)
        infos += struct.pack("<Q", rel)

    out = bytearray(header + meta_bytes + bytes(infos))
    out += b"\x00" * (data_start - len(out))
    for (name, ggml_type, dims, raw), rel in zip(tensors, rels):
        abs_off = data_start + rel
        out += b"\x00" * (abs_off - len(out))
        out += raw

    with open(path, "wb") as f:
        f.write(out)
    return len(out)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    models = os.path.join(root, "models")
    cfg, W = M.read_model(os.path.join(models, "tiny.lem"))

    p1 = os.path.join(models, "tiny.f32.gguf")
    n1 = write_gguf(p1, cfg, W, quantize=False)
    print(f"wrote {p1} ({n1} bytes)")
    p2 = os.path.join(models, "tiny.q8.gguf")
    n2 = write_gguf(p2, cfg, W, quantize=True)
    print(f"wrote {p2} ({n2} bytes)")


if __name__ == "__main__":
    main()
