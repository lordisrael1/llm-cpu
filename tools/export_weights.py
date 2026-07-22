"""Build a tiny, deterministic Llama-architecture model and export it as LEM1
(ADR-004: bootstrap on a tiny model). Build-time only.

  python tools/export_weights.py            -> models/tiny.lem
"""

import os
import numpy as np

import fmt
import model as M

SEED = 1234

# Tiny but architecturally complete: GQA (4 query / 2 kv heads), SwiGLU, 2 layers.
CFG = fmt.Config(
    n_layers=2, dim=64, n_heads=4, n_kv_heads=2, hidden_dim=192,  # 192 = 6*32
    vocab_size=288,           # 256 bytes + BOS + EOS + 30 merges (see tokenizer)
    max_seq=128, bos_id=256, eos_id=257,
    rope_theta=10000.0, rms_eps=1e-5,
)


def build_tensors(cfg):
    rng = np.random.default_rng(SEED)

    def randn(*shape, scale):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    d, hd, nH, nKV = cfg.dim, cfg.head_dim, cfg.n_heads, cfg.n_kv_heads
    h = cfg.hidden_dim
    tensors = [
        ("token_embd.weight", randn(cfg.vocab_size, d, scale=0.05)),
        ("output_norm.weight", (rng.uniform(0.8, 1.2, d)).astype(np.float32)),
        ("output.weight", randn(cfg.vocab_size, d, scale=0.05)),
    ]
    for i in range(cfg.n_layers):
        p = f"blk.{i}."
        tensors += [
            (p + "attn_norm.weight", (rng.uniform(0.8, 1.2, d)).astype(np.float32)),
            (p + "attn_q.weight", randn(nH * hd, d, scale=0.08)),
            (p + "attn_k.weight", randn(nKV * hd, d, scale=0.08)),
            (p + "attn_v.weight", randn(nKV * hd, d, scale=0.08)),
            (p + "attn_output.weight", randn(d, nH * hd, scale=0.08)),
            (p + "ffn_norm.weight", (rng.uniform(0.8, 1.2, d)).astype(np.float32)),
            (p + "ffn_gate.weight", randn(h, d, scale=0.08)),
            (p + "ffn_up.weight", randn(h, d, scale=0.08)),
            (p + "ffn_down.weight", randn(d, h, scale=0.08)),
        ]
    return tensors


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    out_dir = os.path.join(root, "models")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "tiny.lem")

    tensors = build_tensors(CFG)
    fmt.write_model(path, CFG, tensors)
    size = os.path.getsize(path)
    print(f"wrote {path} ({size} bytes, {len(tensors)} tensors, "
          f"dim={CFG.dim} layers={CFG.n_layers} vocab={CFG.vocab_size})")


if __name__ == "__main__":
    main()
