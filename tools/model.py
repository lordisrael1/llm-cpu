"""Tiny Llama-architecture model in numpy: the ground-truth reference (no torch).

The C++ engine must match this math bit-for-bit-close. Both sides implement the
SAME conventions, defined here once:

  * RMSNorm : y = x / sqrt(mean(x^2) + eps) * g
  * RoPE    : half-split (NeoX) style. For head_dim d, half=d/2, i in [0,half):
              freq_i = theta^(-(2i)/d); angle = pos*freq_i
              out[i]      = x[i]*cos - x[i+half]*sin
              out[i+half] = x[i]*sin + x[i+half]*cos
  * matmul  : W is [out,in] row-major; y[o] = dot(W[o,:], x)   (ADR-011)
  * attn    : scores = Q.K / sqrt(head_dim), causal mask, softmax, sum(w*V)
  * GQA     : kv_head = q_head // (n_heads // n_kv_heads)
  * FFN     : down @ (silu(gate @ x) * (up @ x)),  silu(z)=z*sigmoid(z)
"""

import struct
import numpy as np

import fmt


def tensor_names(cfg):
    names = ["token_embd.weight", "output_norm.weight", "output.weight"]
    for i in range(cfg.n_layers):
        p = f"blk.{i}."
        names += [p + n for n in (
            "attn_norm.weight", "attn_q.weight", "attn_k.weight",
            "attn_v.weight", "attn_output.weight", "ffn_norm.weight",
            "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")]
    return names


def read_model(path):
    """Parse a LEM1 file into (cfg, dict[name -> np.ndarray]). Mirrors the C++
    loader; kept permissive here since it only ever reads our own export."""
    with open(path, "rb") as f:
        buf = f.read()
    off = 0

    def take(n):
        nonlocal off
        b = buf[off:off + n]
        off += n
        return b

    assert take(4) == fmt.MAGIC, "bad magic"
    (version,) = struct.unpack("<I", take(4))
    assert version == fmt.VERSION
    (n_layers, dim, n_heads, n_kv_heads, head_dim, hidden_dim, vocab_size,
     max_seq) = struct.unpack("<IIIIIIII", take(32))
    (bos_id, eos_id) = struct.unpack("<ii", take(8))
    (rope_theta, rms_eps) = struct.unpack("<ff", take(8))
    cfg = fmt.Config(n_layers, dim, n_heads, n_kv_heads, hidden_dim,
                     vocab_size, max_seq, bos_id, eos_id, rope_theta, rms_eps)

    (n_tensors,) = struct.unpack("<I", take(4))
    tensors = {}
    for _ in range(n_tensors):
        (name_len,) = struct.unpack("<I", take(4))
        name = take(name_len).decode("ascii")
        (dtype,) = struct.unpack("<I", take(4))
        (ndim,) = struct.unpack("<I", take(4))
        shape = list(struct.unpack("<" + "I" * ndim, take(4 * ndim)))
        (t_off,) = struct.unpack("<Q", take(8))
        (nbytes,) = struct.unpack("<Q", take(8))
        assert dtype == fmt.DTYPE_F32
        arr = np.frombuffer(buf, dtype=np.float32, count=nbytes // 4,
                            offset=t_off).reshape(shape)
        tensors[name] = arr
    return cfg, tensors


def rmsnorm(x, g, eps):
    # x: [dim], g: [dim]
    ms = np.mean(x * x)
    return x / np.sqrt(ms + eps) * g


def silu(z):
    return z / (1.0 + np.exp(-z))


def rope(vec, pos, head_dim, theta):
    # vec: [head_dim] for one head. Returns rotated copy.
    half = head_dim // 2
    out = vec.copy()
    i = np.arange(half)
    freq = theta ** (-(2.0 * i) / head_dim)
    angle = pos * freq
    c, s = np.cos(angle), np.sin(angle)
    x0 = vec[:half]
    x1 = vec[half:]
    out[:half] = x0 * c - x1 * s
    out[half:] = x0 * s + x1 * c
    return out


def forward(cfg, W, tokens, capture=None):
    """Full prefill forward over `tokens`. Returns logits at the LAST position
    [vocab]. If `capture` is a dict, records last-position residual vectors at
    named checkpoints for layer-by-layer validation (Section 18)."""
    T = len(tokens)
    dim = cfg.dim
    hd = cfg.head_dim
    nH = cfg.n_heads
    nKV = cfg.n_kv_heads
    group = nH // nKV
    scale = 1.0 / np.sqrt(hd)

    emb = W["token_embd.weight"]  # [vocab, dim]
    x = np.stack([emb[t].astype(np.float64) for t in tokens])  # [T, dim] f64

    if capture is not None:
        capture["embed"] = x[-1].copy()

    for L in range(cfg.n_layers):
        p = f"blk.{L}."
        an = W[p + "attn_norm.weight"].astype(np.float64)
        wq = W[p + "attn_q.weight"].astype(np.float64)
        wk = W[p + "attn_k.weight"].astype(np.float64)
        wv = W[p + "attn_v.weight"].astype(np.float64)
        wo = W[p + "attn_output.weight"].astype(np.float64)

        # --- attention ---
        xn = np.stack([rmsnorm(x[t], an, cfg.rms_eps) for t in range(T)])
        q = xn @ wq.T  # [T, nH*hd]
        k = xn @ wk.T  # [T, nKV*hd]
        v = xn @ wv.T  # [T, nKV*hd]

        # RoPE on each head of q and k
        for t in range(T):
            for h in range(nH):
                q[t, h*hd:(h+1)*hd] = rope(q[t, h*hd:(h+1)*hd], t, hd, cfg.rope_theta)
            for h in range(nKV):
                k[t, h*hd:(h+1)*hd] = rope(k[t, h*hd:(h+1)*hd], t, hd, cfg.rope_theta)

        attn_out = np.zeros((T, nH * hd))
        for h in range(nH):
            kvh = h // group
            for t in range(T):
                qh = q[t, h*hd:(h+1)*hd]
                scores = np.array([np.dot(qh, k[s, kvh*hd:(kvh+1)*hd]) * scale
                                   for s in range(t + 1)])
                scores -= scores.max()
                w = np.exp(scores)
                w /= w.sum()
                acc = np.zeros(hd)
                for s in range(t + 1):
                    acc += w[s] * v[s, kvh*hd:(kvh+1)*hd]
                attn_out[t, h*hd:(h+1)*hd] = acc

        x = x + attn_out @ wo.T  # residual

        # --- FFN (SwiGLU) ---
        fn = W[p + "ffn_norm.weight"].astype(np.float64)
        wg = W[p + "ffn_gate.weight"].astype(np.float64)
        wu = W[p + "ffn_up.weight"].astype(np.float64)
        wd = W[p + "ffn_down.weight"].astype(np.float64)
        xn2 = np.stack([rmsnorm(x[t], fn, cfg.rms_eps) for t in range(T)])
        g = silu(xn2 @ wg.T)
        u = xn2 @ wu.T
        x = x + (g * u) @ wd.T

        if capture is not None:
            capture[f"layer{L}"] = x[-1].copy()

    # final norm + projection at last position
    on = W["output_norm.weight"].astype(np.float64)
    xf = rmsnorm(x[-1], on, cfg.rms_eps)
    if capture is not None:
        capture["final_norm"] = xf.copy()
    logits = W["output.weight"].astype(np.float64) @ xf  # [vocab]
    return logits
