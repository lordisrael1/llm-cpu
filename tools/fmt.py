"""LEM1 — the engine's trivial custom weights format (ADR-006).

Layout (all little-endian):

  magic      char[4] = 'LEM1'
  version    u32     = 1
  --- hyperparameters ---
  n_layers   u32
  dim        u32     (d_model)
  n_heads    u32
  n_kv_heads u32     (GQA; <= n_heads, divides n_heads)
  head_dim   u32     (n_heads*head_dim == dim)
  hidden_dim u32     (SwiGLU inner width, d_ff)
  vocab_size u32
  max_seq    u32     (context length cap)
  bos_id     i32
  eos_id     i32
  rope_theta f32
  rms_eps    f32
  --- tensor table ---
  n_tensors  u32
  per tensor:
    name_len u32
    name     char[name_len]   (ASCII; data only, never a path -- Section 21)
    dtype    u32              (0 = F32, 1 = Q8_0, 2 = Q4_0)
    ndim     u32              (1..4)
    shape    u32[ndim]        (row-major, output-contiguous -- ADR-011)
    offset   u64              (absolute file offset of the tensor's bytes)
    nbytes   u64
  --- data section ---
  tensor bytes at their declared offsets (32-byte aligned)

This module is build-time only (ADR-017). It is written to mirror, byte for
byte, what the C++ loader in src/loader.cpp will parse -- and the C++ loader
treats every one of these fields as hostile (ADR-020).
"""

import struct

MAGIC = b"LEM1"
VERSION = 1
ALIGN = 32

DTYPE_F32 = 0
DTYPE_Q8_0 = 1
DTYPE_Q4_0 = 2
DTYPE_Q8_0F = 3  # Q8_0 with fp32 block scale (ARMv9 paper: skip FP16->FP32)


class Config:
    def __init__(self, n_layers, dim, n_heads, n_kv_heads, hidden_dim,
                 vocab_size, max_seq, bos_id, eos_id,
                 rope_theta=10000.0, rms_eps=1e-5):
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_layers = n_layers
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.max_seq = max_seq
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.rope_theta = rope_theta
        self.rms_eps = rms_eps


def _align_up(n, a):
    return (n + a - 1) // a * a


def write_model_raw(path, cfg, descs):
    """descs: list of (name, dtype, shape_list, raw_bytes). Writes LEM1."""
    header = bytearray()
    header += MAGIC
    header += struct.pack("<I", VERSION)
    header += struct.pack("<IIIIIIII",
                          cfg.n_layers, cfg.dim, cfg.n_heads, cfg.n_kv_heads,
                          cfg.head_dim, cfg.hidden_dim, cfg.vocab_size, cfg.max_seq)
    header += struct.pack("<ii", cfg.bos_id, cfg.eos_id)
    header += struct.pack("<ff", cfg.rope_theta, cfg.rms_eps)
    header += struct.pack("<I", len(descs))

    def desc_bytes(name_b, shape):
        return 4 + len(name_b) + 4 + 4 + 4 * len(shape) + 8 + 8

    items = []
    for name, dtype, shape, raw in descs:
        items.append([name.encode("ascii"), dtype, list(shape), len(raw), raw])

    table_len = sum(desc_bytes(d[0], d[2]) for d in items)
    data_start = _align_up(len(header) + table_len, ALIGN)

    off = data_start
    for d in items:
        off = _align_up(off, ALIGN)
        d.append(off)
        off += d[3]

    for name_b, dtype, shape, nb, raw, offset in items:
        header += struct.pack("<I", len(name_b))
        header += name_b
        header += struct.pack("<I", dtype)
        header += struct.pack("<I", len(shape))
        for s in shape:
            header += struct.pack("<I", s)
        header += struct.pack("<Q", offset)
        header += struct.pack("<Q", nb)

    with open(path, "wb") as f:
        f.write(header)
        pos = len(header)
        for name_b, dtype, shape, nb, raw, offset in items:
            pad = offset - pos
            if pad > 0:
                f.write(b"\x00" * pad)
                pos += pad
            f.write(raw)
            pos += nb


def write_model(path, cfg, tensors):
    """tensors: list of (name, numpy_float32_array). Writes LEM1 to `path`."""
    import numpy as np

    # Serialize header + tensor table first to compute the data offset.
    header = bytearray()
    header += MAGIC
    header += struct.pack("<I", VERSION)
    header += struct.pack("<IIIIIIII",
                          cfg.n_layers, cfg.dim, cfg.n_heads, cfg.n_kv_heads,
                          cfg.head_dim, cfg.hidden_dim, cfg.vocab_size, cfg.max_seq)
    header += struct.pack("<ii", cfg.bos_id, cfg.eos_id)
    header += struct.pack("<ff", cfg.rope_theta, cfg.rms_eps)
    header += struct.pack("<I", len(tensors))

    # Build the tensor descriptors with placeholder offsets, then fix them up
    # once we know where the aligned data section starts.
    descs = []
    for name, arr in tensors:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        nb = arr.nbytes
        name_b = name.encode("ascii")
        shape = list(arr.shape)
        descs.append([name_b, DTYPE_F32, shape, nb, arr])

    # First pass: measure descriptor bytes (offset field is fixed size u64).
    def desc_bytes(name_b, shape):
        return 4 + len(name_b) + 4 + 4 + 4 * len(shape) + 8 + 8

    table_len = sum(desc_bytes(d[0], d[2]) for d in descs)
    data_start = _align_up(len(header) + table_len, ALIGN)

    # Assign aligned offsets.
    off = data_start
    for d in descs:
        off = _align_up(off, ALIGN)
        d.append(off)  # d[5] = offset
        off += d[3]    # nbytes

    # Emit table.
    for name_b, dtype, shape, nb, arr, offset in descs:
        header += struct.pack("<I", len(name_b))
        header += name_b
        header += struct.pack("<I", dtype)
        header += struct.pack("<I", len(shape))
        for s in shape:
            header += struct.pack("<I", s)
        header += struct.pack("<Q", offset)
        header += struct.pack("<Q", nb)

    with open(path, "wb") as f:
        f.write(header)
        pos = len(header)
        for name_b, dtype, shape, nb, arr, offset in descs:
            pad = offset - pos
            if pad > 0:
                f.write(b"\x00" * pad)
                pos += pad
            f.write(arr.tobytes())
            pos += nb
