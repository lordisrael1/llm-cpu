"""Emit a Q6_K test vector to validate the C++ Q6_K dequantizer (ggml type 14).

We can't quantize the tiny model to Q6_K (its rows aren't multiples of 256), so
this exercises the KERNEL: encode a known float row to the exact llama.cpp Q6_K
block layout, and let the C++ side dequantize and compare. A naive-but-valid
encoder is enough -- the point is that the bit layout round-trips, which means
the C++ dequant also reads real llama.cpp Q6_K tensors correctly.

Writes models/q6k_test.bin: u32 n; f32[n] original; then the Q6_K bytes.
"""

import os
import struct
import numpy as np

QK_K = 256
Q6_K_BLOCK_BYTES = 210


def encode_q6_k_row(vals):
    out = bytearray()
    nb = len(vals) // QK_K
    for sb in range(nb):
        block = vals[sb * QK_K:(sb + 1) * QK_K].astype(np.float64)
        sub_scale = np.zeros(16)
        for j in range(16):
            m = float(np.max(np.abs(block[j * 16:(j + 1) * 16])))
            sub_scale[j] = m / 31.0 if m > 0 else 0.0
        dmax = float(np.max(sub_scale))
        d = dmax / 127.0 if dmax > 0 else 0.0
        sc = np.zeros(16, dtype=np.int32)
        for j in range(16):
            sc[j] = int(np.clip(round(sub_scale[j] / d), 0, 127)) if d > 0 else 0
        Q = np.zeros(QK_K, dtype=np.int32)
        for p in range(QK_K):
            eff = d * sc[p // 16]
            if eff > 0:
                Q[p] = int(np.clip(round(block[p] / eff) + 32, 0, 63))
            else:
                Q[p] = 32
        ql = bytearray(128)
        qh = bytearray(64)
        for hh in range(2):
            base = hh * 128
            qlo = hh * 64
            qho = hh * 32
            for l in range(32):
                q0, q1, q2, q3 = (int(Q[base + l]), int(Q[base + l + 32]),
                                  int(Q[base + l + 64]), int(Q[base + l + 96]))
                ql[qlo + l] = (q0 & 0xF) | ((q2 & 0xF) << 4)
                ql[qlo + l + 32] = (q1 & 0xF) | ((q3 & 0xF) << 4)
                qh[qho + l] = (((q0 >> 4) & 3) | (((q1 >> 4) & 3) << 2) |
                               (((q2 >> 4) & 3) << 4) | (((q3 >> 4) & 3) << 6))
        out += bytes(ql)
        out += bytes(qh)
        out += np.array(sc, dtype=np.int8).tobytes()
        out += np.float16(d).tobytes()
    return bytes(out)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    models = os.path.join(os.path.dirname(here), "models")
    os.makedirs(models, exist_ok=True)
    rng = np.random.default_rng(7)
    n = 512  # two super-blocks
    vals = (rng.standard_normal(n) * 0.1).astype(np.float32)
    q6 = encode_q6_k_row(vals)
    assert len(q6) == (n // QK_K) * Q6_K_BLOCK_BYTES
    b = bytearray()
    b += struct.pack("<I", n)
    b += vals.tobytes()
    b += q6
    path = os.path.join(models, "q6k_test.bin")
    with open(path, "wb") as f:
        f.write(b)
    print(f"wrote {path} (n={n}, {len(q6)} q6_k bytes)")


if __name__ == "__main__":
    main()
