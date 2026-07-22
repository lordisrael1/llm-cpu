"""Read the F32 tiny.lem and re-export Q8_0 and Q4_0 variants (Phase 7).

Quantizes the 2D matmul weights (attn q/k/v/output, ffn gate/up/down, and the
output projection); keeps the token embedding and all norms in F32. Produces
models/tiny.q8.lem and models/tiny.q4.lem.

  python tools/export_quantized.py
"""

import os
import numpy as np

import fmt
import model as M
import quantize as Q

# 2D weights to quantize (their input dim is a multiple of 32).
QUANT_SUFFIXES = ("attn_q.weight", "attn_k.weight", "attn_v.weight",
                  "attn_output.weight", "ffn_gate.weight", "ffn_up.weight",
                  "ffn_down.weight")


def should_quantize(name):
    if name == "output.weight":
        return True
    return any(name.endswith(s) for s in QUANT_SUFFIXES)


def build_descs(cfg, W, dtype):
    descs = []
    for name in M.tensor_names(cfg):
        arr = np.ascontiguousarray(W[name], dtype=np.float32)
        if should_quantize(name):
            raw = Q.quantize_tensor(arr, dtype)
            descs.append((name, dtype, list(arr.shape), raw))
        else:
            descs.append((name, fmt.DTYPE_F32, list(arr.shape), arr.tobytes()))
    return descs


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    models = os.path.join(root, "models")
    cfg, W = M.read_model(os.path.join(models, "tiny.lem"))

    for dtype, fname in ((fmt.DTYPE_Q8_0, "tiny.q8.lem"),
                         (fmt.DTYPE_Q4_0, "tiny.q4.lem"),
                         (fmt.DTYPE_Q8_0F, "tiny.q8f.lem")):
        descs = build_descs(cfg, W, dtype)
        path = os.path.join(models, fname)
        fmt.write_model_raw(path, cfg, descs)
        size = os.path.getsize(path)
        print(f"wrote {path} ({size} bytes)")

    f32_size = os.path.getsize(os.path.join(models, "tiny.lem"))
    print(f"  (F32 model is {f32_size} bytes)")


if __name__ == "__main__":
    main()
