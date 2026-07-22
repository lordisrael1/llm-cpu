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


def kv_str_array(k, strings):
    b = gstr(k) + struct.pack("<I", 9)      # ARRAY
    b += struct.pack("<I", 8)               # elem type STRING
    b += struct.pack("<Q", len(strings))
    for s in strings:
        b += gstr(s)
    return b


def bytes_to_unicode():
    """GPT-2 byte -> printable codepoint bijection (matches src/tokenizer.cpp)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def train_gpt2_bpe(corpus, n_merges, b2u):
    docs = [[b2u[b] for b in doc] for doc in corpus]
    merges = []
    for _ in range(n_merges):
        counts = {}
        for d in docs:
            for i in range(len(d) - 1):
                p = (d[i], d[i + 1])
                counts[p] = counts.get(p, 0) + 1
        if not counts:
            break
        best = max(counts, key=lambda p: (counts[p], p))
        merges.append(best)
        a, b = best
        for d in docs:
            i, out = 0, []
            while i < len(d):
                if i < len(d) - 1 and d[i] == a and d[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(d[i])
                    i += 1
            d[:] = out
    return merges


# Llama-3 chat special tokens (subset), injected as whole vocab entries.
SPECIALS = ["<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>",
            "<|end_header_id|>", "<|eot_id|>"]


def build_gpt2_tokenizer(n_extra):
    b2u = bytes_to_unicode()
    corpus = [
        b"the quick brown fox jumps over the lazy dog",
        b"hello world hello there hello again",
        b"tokenization turns text into tokens",
        "cafe naive resume elan".encode("utf-8"),
    ]
    n_merges = n_extra - len(SPECIALS)
    merges = train_gpt2_bpe(corpus, n_merges, b2u)
    # ids: bytes[0..255], specials[256..], merges[...]
    tokens = ([b2u[b] for b in range(256)] + list(SPECIALS) +
              [a + b for (a, b) in merges])
    merge_strs = [a + " " + b for (a, b) in merges]
    return tokens, merge_strs


def align_up(x, a):
    return (x + a - 1) // a * a


def build_metadata(cfg, embed_tokenizer=False):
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
    if embed_tokenizer:
        # vocab_size = 256 + n_merges; match the model's vocab (cfg.vocab_size).
        tokens, merges = build_gpt2_tokenizer(cfg.vocab_size - 256)
        kvs.append(kv_str("tokenizer.ggml.model", "gpt2"))
        kvs.append(kv_str_array("tokenizer.ggml.tokens", tokens))
        kvs.append(kv_str_array("tokenizer.ggml.merges", merges))
    return b"".join(kvs), len(kvs)


def permute_qk(w, n_head):
    """HF -> llama.cpp Q/K row permutation, so llama.cpp's interleaved RoPE
    matches HF's half-split RoPE. The engine un-permutes this on load."""
    out, dim = w.shape
    head_dim = out // n_head
    return (w.reshape(n_head, 2, head_dim // 2, dim)
             .swapaxes(1, 2)
             .reshape(out, dim))


def tensor_raw(name, arr, quantize):
    """Returns (ggml_type, dims_ggml_order, raw_bytes)."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    dims = list(reversed(list(arr.shape)))  # ggml order: ne[0] = in
    is_2d_weight = arr.ndim == 2
    if quantize and is_2d_weight and name != "token_embd.weight":
        raw = Q.quantize_tensor(arr, fmt.DTYPE_Q8_0)
        return GGML_Q8_0, dims, raw
    return GGML_F32, dims, arr.tobytes()


def write_gguf(path, cfg, W, quantize, embed_tokenizer=False, tied=False):
    meta_bytes, kv_count = build_metadata(cfg, embed_tokenizer)
    names = M.tensor_names(cfg)
    if tied:  # omit output.weight -> model must fall back to token_embd
        names = [n for n in names if n != "output.weight"]

    tensors = []
    for name in names:
        w = W[name]
        # Permute Q/K to the llama.cpp convention (un-permuted by the engine).
        if name.endswith("attn_q.weight"):
            w = permute_qk(w, cfg.n_heads)
        elif name.endswith("attn_k.weight"):
            w = permute_qk(w, cfg.n_kv_heads)
        ggml_type, dims, raw = tensor_raw(name, w, quantize)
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
    p3 = os.path.join(models, "tiny.tok.gguf")
    n3 = write_gguf(p3, cfg, W, quantize=False, embed_tokenizer=True)
    print(f"wrote {p3} ({n3} bytes, with embedded gpt2 tokenizer)")
    p4 = os.path.join(models, "tiny.tied.gguf")
    n4 = write_gguf(p4, cfg, W, quantize=False, tied=True)
    print(f"wrote {p4} ({n4} bytes, tied embeddings / no output.weight)")


if __name__ == "__main__":
    main()
