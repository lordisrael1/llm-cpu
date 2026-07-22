# Memory Index

- [LLM Engine — Overview](project-llm-engine-overview.md) — from-scratch CPU-first C++ transformer inference engine (llama.cpp-style), Windows laptop
- [LLM Engine — Decisions](project-llm-engine-decisions.md) — binding ADR choices: C++17, CPU-first, Llama small model, custom-then-GGUF, hand-written kernels, mmap+arena
- [LLM Engine — Security](project-llm-engine-security.md) — v2 hardening discipline: hostile model files, sanitizers/fuzzing, concurrency integrity, output safety
- [LLM Engine — Roadmap](project-llm-engine-roadmap.md) — 9-phase plan; status: Phases 0–8 built/tested/committed, 70 tests green under ASan; Phase 9 (CLI polish) remains
- [LLM Engine — SuperSpec](project-llm-engine-superspec.md) — multi-drafter speculative decoding (HPCC 2025 paper), CPU adaptation, output == greedy invariant
- [LLM Engine — Papers](project-llm-engine-papers.md) — research papers implemented: ARMv9 fp32-dequant, Initial-Key Cache (selective KV), + min-p/AVX-512/GGUF-tokenizer extras
