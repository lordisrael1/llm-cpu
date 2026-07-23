"""Emit K-quant test vectors to validate the C++ dequantizers (Q6_K, Q4_K, Q5_K).

We can't quantize the tiny model to K-quants (its rows aren't multiples of 256),
so this exercises the KERNELS: encode a known float row to the exact llama.cpp
block layout, and let the C++ side dequantize and compare. A naive-but-valid
encoder is enough -- the point is that the bit layout round-trips, which means
the C++ dequant also reads real llama.cpp K-quant tensors correctly.

Writes models/{q6k,q4k,q5k}_test.bin: u32 n; f32[n] original; then block bytes.
"""

import os
import struct
import numpy as np

QK_K = 256
Q6_K_BLOCK_BYTES = 210
Q4_K_BLOCK_BYTES = 144
Q5_K_BLOCK_BYTES = 176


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


def _pack_scales_k4(sc, mq):
    """Pack 8 (scale, min) 6-bit pairs into 12 bytes (get_scale_min_k4 layout)."""
    out = bytearray(12)
    for j in range(4):
        out[j] = (sc[j] & 63) | (((sc[j + 4] >> 4) & 3) << 6)
        out[j + 4] = (mq[j] & 63) | (((mq[j + 4] >> 4) & 3) << 6)
        out[j + 8] = (sc[j + 4] & 0xF) | ((mq[j + 4] & 0xF) << 4)
    return bytes(out)


def _affine_sub_quant(vals, qmax):
    """Per-32 affine quantization shared by Q4_K (qmax=15) and Q5_K (qmax=31).

    Returns (d, dmin, sc[8], mq[8], Q[256]) for one super-block, where
    v = d*sc[j]*q - dmin*mq[j].
    """
    sub_scale = np.zeros(8)
    sub_min = np.zeros(8)
    for j in range(8):
        s = vals[j * 32:(j + 1) * 32]
        mn = float(np.min(s))
        mx = float(np.max(s))
        the_min = -mn if mn < 0 else 0.0
        sub_min[j] = the_min
        sub_scale[j] = (mx + the_min) / qmax if (mx + the_min) > 0 else 0.0
    dmax = float(np.max(sub_scale))
    mmax = float(np.max(sub_min))
    d = dmax / 63.0 if dmax > 0 else 0.0
    dmin = mmax / 63.0 if mmax > 0 else 0.0
    sc = np.zeros(8, dtype=np.int32)
    mq = np.zeros(8, dtype=np.int32)
    for j in range(8):
        sc[j] = int(np.clip(round(sub_scale[j] / d), 0, 63)) if d > 0 else 0
        mq[j] = int(np.clip(round(sub_min[j] / dmin), 0, 63)) if dmin > 0 else 0
    Q = np.zeros(QK_K, dtype=np.int32)
    for p in range(QK_K):
        j = p // 32
        d1 = d * sc[j]
        m1 = dmin * mq[j]
        if d1 > 0:
            Q[p] = int(np.clip(round((float(vals[p]) + m1) / d1), 0, qmax))
    return d, dmin, sc, mq, Q


def encode_q4_k_row(vals):
    out = bytearray()
    for sb in range(len(vals) // QK_K):
        block = vals[sb * QK_K:(sb + 1) * QK_K].astype(np.float64)
        d, dmin, sc, mq, Q = _affine_sub_quant(block, 15)
        out += np.float16(d).tobytes()
        out += np.float16(dmin).tobytes()
        out += _pack_scales_k4(sc, mq)
        qs = bytearray(QK_K // 2)
        for c in range(4):  # 64-value chunks: low nibbles then high nibbles
            for l in range(32):
                qs[c * 32 + l] = int(Q[c * 64 + l]) | (int(Q[c * 64 + 32 + l]) << 4)
        out += bytes(qs)
    return bytes(out)


def encode_q5_k_row(vals):
    out = bytearray()
    for sb in range(len(vals) // QK_K):
        block = vals[sb * QK_K:(sb + 1) * QK_K].astype(np.float64)
        d, dmin, sc, mq, Q = _affine_sub_quant(block, 31)
        out += np.float16(d).tobytes()
        out += np.float16(dmin).tobytes()
        out += _pack_scales_k4(sc, mq)
        qh = bytearray(QK_K // 8)
        qs = bytearray(QK_K // 2)
        for c in range(4):
            for l in range(32):
                qlo, qhi = int(Q[c * 64 + l]), int(Q[c * 64 + 32 + l])
                qs[c * 32 + l] = (qlo & 0xF) | ((qhi & 0xF) << 4)
                qh[l] |= ((qlo >> 4) & 1) << (2 * c)
                qh[l] |= ((qhi >> 4) & 1) << (2 * c + 1)
        out += bytes(qh)
        out += bytes(qs)
    return bytes(out)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    models = os.path.join(os.path.dirname(here), "models")
    os.makedirs(models, exist_ok=True)
    rng = np.random.default_rng(7)
    n = 512  # two super-blocks
    vals = (rng.standard_normal(n) * 0.1).astype(np.float32)
    jobs = [
        ("q6k_test.bin", encode_q6_k_row, Q6_K_BLOCK_BYTES),
        ("q4k_test.bin", encode_q4_k_row, Q4_K_BLOCK_BYTES),
        ("q5k_test.bin", encode_q5_k_row, Q5_K_BLOCK_BYTES),
    ]
    for fname, encode, block_bytes in jobs:
        q = encode(vals)
        assert len(q) == (n // QK_K) * block_bytes
        b = bytearray()
        b += struct.pack("<I", n)
        b += vals.tobytes()
        b += q
        path = os.path.join(models, fname)
        with open(path, "wb") as f:
            f.write(b)
        print(f"wrote {path} (n={n}, {len(q)} block bytes)")


if __name__ == "__main__":
    main()
