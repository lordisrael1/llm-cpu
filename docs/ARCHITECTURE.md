# Architecture — code → ADR map

This engine implements *The LLM Inference Engine Bible v2*. The bible (the design
source of truth, Parts I–VI, ADRs 001–025) is the specification; this document
maps the shipped code to it. Dependencies flow one way: App → Runtime → Ops/Tensor.

## Components

| Area | Files | ADRs / Sections |
|------|-------|-----------------|
| Tensor (non-owning view) | `include/engine/tensor.h` | §11, ADR-011 |
| Error taxonomy + Result | `include/engine/result.h`, `src/result.cpp` | ADR-015, ADR-023 |
| Checked size arithmetic | `include/engine/checked.h` | §21 |
| Math kernels (scalar) | `include/engine/ops.h`, `src/ops.cpp` | §12, §5, ADR-007 |
| AVX2 / AVX-512 kernels | `src/ops_avx2.cpp`, `src/ops_avx512.cpp` | ADR-008 |
| Quantization (Q8_0/Q4_0) | `include/engine/quant.h`, `src/quant.cpp` | §9, ADR-005 |
| Custom LEM1 loader | `src/loader.cpp` | ADR-006, ADR-020, §21 |
| GGUF reader + mmap | `src/gguf.cpp`, `src/platform.cpp` | ADR-012, ADR-020, §21 |
| Tokenizer (byte-BPE) | `src/tokenizer.cpp` | §4, §17 |
| KV cache | `include/engine/kv_cache.h` | ADR-010, §6 |
| Forward pass (batched, Phase 2) | `src/forward.cpp` | §5, §18 |
| Runtime (state machine + arena) | `src/runtime.cpp` | §23, ADR-024, ADR-012 |
| Thread pool | `src/threadpool.cpp` | ADR-009, ADR-024 |
| Sampler | `src/sampler.cpp` | §7, ADR-013 |
| Generation loop | `src/generate.cpp` | §8 |
| SuperSpec speculative decoding | `src/speculative.cpp` | HPCC 2025 paper |
| Output sanitization | `src/sanitize.cpp` | ADR-025, §25 |
| CLI | `app/main.cpp` | ADR-016, ADR-023, ADR-025 |

## Numeric conventions (mirrored in `tools/model.py` and the engine)

- **RMSNorm**: `x / sqrt(mean(x²) + eps) * g`
- **RoPE**: half-split (NeoX) — for head_dim `d`, half=`d/2`, freq_i = `θ^(-2i/d)`
- **matmul**: `W` is `[out, in]` row-major, output-contiguous; `y[o]=dot(W[o,:],x)`
- **attention**: `softmax(Q·K / √head_dim)` with causal mask; GQA kv_head = `q_head / (n_heads/n_kv_heads)`
- **SwiGLU**: `down(silu(gate(x)) * up(x))`

## Validation strategy (§18, ADR-014)

`tools/dump_reference.py` runs the numpy model over a fixed prompt and dumps
logits, per-layer checkpoints, and a greedy continuation. The C++ engine must
match: cosine > 0.999 layer-by-layer and identical greedy tokens. This is the
"is my math wrong vs my parser wrong" firewall (ADR-006).

## Hardening gates (Part III)

- **Sanitizers**: every phase's DoD includes a clean AddressSanitizer run
  (`tools\build.cmd Debug ASAN`). MSVC ASan is used; UBSan/libFuzzer (ADR-021/022)
  need clang, which is not installed here — the GGUF/LEM **mutation-fuzz** tests
  in `tests/test_gguf.cpp` stand in (800 iterations under ASan).
- **Determinism** (ADR-019/024): 1-thread vs N-thread output is bit-identical,
  and AVX2 == scalar bit-exact (shared 8-lane FMA accumulation order). AVX-512
  is a 16-lane tier validated to tolerance; AVX2 remains the reproducible path.
- **Fail-closed**: all loaders reject malformed input with a named Format error;
  verified with hand-crafted malformed files and mutation fuzzing.

## Known gaps / honest notes

- The bundled model has random untrained weights (engine validation, not language).
- SuperSpec provides the architecture + correctness, not GPU-batched throughput
  (see README).
- AVX-512 compiles but is unexercised on this CPU (no AVX-512); the runtime
  selects AVX2 here.
- clang-only tooling (UBSan, libFuzzer) is not wired because only MSVC is present.
