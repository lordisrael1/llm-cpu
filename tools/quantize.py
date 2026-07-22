"""Q8_0 / Q4_0 block quantizers (Section 9), matching src/quant.cpp dequant.

Block = 32 values, one fp16 scale.
  Q8_0: v = q_int8 * d,           d = amax/127
  Q4_0: v = (nibble-8) * d,       d = max_signed/-8, packed byte i = val i (low)
        + val i+16 (high)
Build-time only.
"""

import numpy as np

import fmt

QK = 32


def _fp16_bytes(x):
    return np.float16(x).tobytes()


def quantize_q8_0_row(row):
    assert row.shape[0] % QK == 0
    out = bytearray()
    for b in range(0, row.shape[0], QK):
        block = row[b:b + QK].astype(np.float64)
        amax = float(np.max(np.abs(block)))
        d = amax / 127.0 if amax > 0 else 0.0
        out += _fp16_bytes(d)
        if d > 0:
            q = np.round(block / d).astype(np.int32)
        else:
            q = np.zeros(QK, dtype=np.int32)
        q = np.clip(q, -127, 127).astype(np.int8)
        out += q.tobytes()
    return bytes(out)


def quantize_q8_0f_row(row):
    """Q8_0 with an fp32 block scale (ARMv9 paper): 4-byte scale + 32 int8."""
    assert row.shape[0] % QK == 0
    out = bytearray()
    for b in range(0, row.shape[0], QK):
        block = row[b:b + QK].astype(np.float64)
        amax = float(np.max(np.abs(block)))
        d = amax / 127.0 if amax > 0 else 0.0
        out += np.float32(d).tobytes()  # fp32 scale, not fp16
        if d > 0:
            q = np.round(block / d).astype(np.int32)
        else:
            q = np.zeros(QK, dtype=np.int32)
        q = np.clip(q, -127, 127).astype(np.int8)
        out += q.tobytes()
    return bytes(out)


def quantize_q4_0_row(row):
    assert row.shape[0] % QK == 0
    out = bytearray()
    for b in range(0, row.shape[0], QK):
        block = row[b:b + QK].astype(np.float64)
        # max by absolute value, keeping sign (llama.cpp convention)
        idx = int(np.argmax(np.abs(block)))
        maxv = float(block[idx])
        d = maxv / -8.0
        out += _fp16_bytes(d)
        if d != 0.0:
            iid = 1.0 / d
            q = np.clip(np.round(block * iid).astype(np.int32) + 8, 0, 15)
        else:
            q = np.full(QK, 8, dtype=np.int32)
        packed = bytearray(QK // 2)
        for i in range(QK // 2):
            packed[i] = (q[i] & 0x0F) | ((q[i + QK // 2] & 0x0F) << 4)
        out += bytes(packed)
    return bytes(out)


def quantize_tensor(arr, dtype):
    """arr: 2D float32 [out, in], in % 32 == 0. Returns raw bytes."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    assert arr.ndim == 2 and arr.shape[1] % QK == 0
    if dtype == fmt.DTYPE_Q8_0:
        fn = quantize_q8_0_row
    elif dtype == fmt.DTYPE_Q8_0F:
        fn = quantize_q8_0f_row
    else:
        fn = quantize_q4_0_row
    out = bytearray()
    for r in range(arr.shape[0]):
        out += fn(arr[r])
    return bytes(out)
