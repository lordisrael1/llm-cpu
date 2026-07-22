"""Run the numpy reference forward over a fixed prompt and dump reference data
the C++ engine must match (Section 18, ADR-014):

  * config echo
  * prompt token ids
  * per-checkpoint last-position residual vectors (embed, layerN, final_norm)
  * first-token logits [vocab]  (distribution for the token after the prompt)
  * greedy continuation token ids (for the Phase 4 greedy-match gate)

  python tools/dump_reference.py   -> models/reference.json
"""

import json
import os
import struct
import numpy as np

import model as M


def write_bin(path, cfg, prompt, capture, logits, greedy):
    """Compact binary sidecar the C++ tests read without a JSON dependency
    (ADR-017). Floats stored as f64 so the f32 engine can be compared tightly."""
    b = bytearray()
    b += b"LREF"
    b += struct.pack("<I", 1)
    b += struct.pack("<IIIIIIII", cfg.n_layers, cfg.dim, cfg.n_heads,
                     cfg.n_kv_heads, cfg.head_dim, cfg.hidden_dim,
                     cfg.vocab_size, cfg.max_seq)
    b += struct.pack("<ii", cfg.bos_id, cfg.eos_id)
    b += struct.pack("<ff", cfg.rope_theta, cfg.rms_eps)
    b += struct.pack("<I", len(prompt))
    for t in prompt:
        b += struct.pack("<i", t)
    b += struct.pack("<I", len(capture))
    for name, vec in capture.items():
        nb = name.encode("ascii")
        b += struct.pack("<I", len(nb)) + nb
        b += struct.pack("<I", len(vec))
        b += struct.pack("<%dd" % len(vec), *[float(x) for x in vec])
    b += struct.pack("<I", len(logits))
    b += struct.pack("<%dd" % len(logits), *[float(x) for x in logits])
    b += struct.pack("<I", len(greedy))
    for t in greedy:
        b += struct.pack("<i", t)
    with open(path, "wb") as f:
        f.write(b)

# Fixed validation prompt: BOS + a handful of in-range byte tokens.
PROMPT = [256, 72, 101, 108, 108, 111]   # BOS, "Hello"
GREEDY_STEPS = 24


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    model_path = os.path.join(root, "models", "tiny.lem")
    cfg, W = M.read_model(model_path)

    capture = {}
    logits = M.forward(cfg, W, PROMPT, capture=capture)

    # Greedy continuation: re-run full forward each step (reference is simple,
    # not fast). Stop early on EOS.
    seq = list(PROMPT)
    greedy = []
    for _ in range(GREEDY_STEPS):
        lg = M.forward(cfg, W, seq)
        nxt = int(np.argmax(lg))
        greedy.append(nxt)
        if nxt == cfg.eos_id:
            break
        seq.append(nxt)

    ref = {
        "config": {
            "n_layers": cfg.n_layers, "dim": cfg.dim, "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_kv_heads, "head_dim": cfg.head_dim,
            "hidden_dim": cfg.hidden_dim, "vocab_size": cfg.vocab_size,
            "max_seq": cfg.max_seq, "bos_id": cfg.bos_id, "eos_id": cfg.eos_id,
            "rope_theta": cfg.rope_theta, "rms_eps": cfg.rms_eps,
        },
        "prompt": PROMPT,
        "checkpoints": {k: [float(x) for x in v] for k, v in capture.items()},
        "logits": [float(x) for x in logits],
        "greedy": greedy,
    }
    out = os.path.join(root, "models", "reference.json")
    with open(out, "w") as f:
        json.dump(ref, f)
    out_bin = os.path.join(root, "models", "reference.bin")
    write_bin(out_bin, cfg, PROMPT, capture, list(logits), greedy)
    print(f"wrote {out}")
    print(f"wrote {out_bin}")
    print(f"  prompt={PROMPT}")
    print(f"  argmax(first logits)={int(np.argmax(logits))}  "
          f"max={max(ref['logits']):.4f}")
    print(f"  greedy={greedy}")


if __name__ == "__main__":
    main()
