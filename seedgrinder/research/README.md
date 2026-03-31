# Seedgrinder Research References

Research materials for deterministic LLM inference and agent replay.

## PDFs
- `pdfs/flash-attention-v1.pdf` — Dao et al. 2022, FlashAttention
- `pdfs/flash-attention-v2.pdf` — Dao 2023, FlashAttention-2

## Text References
- `text/01-tml-defeating-nondeterminism.md` — Horace He / TML: the foundational article on batch invariance
- `text/02-flash-attention-v1.md` — FlashAttention paper summary + determinism relevance
- `text/03-flash-attention-v2.md` — FlashAttention-2 summary + why multi-block breaks determinism
- `text/04-cublas-reproducibility.md` — NVIDIA cuBLAS reproducibility docs
- `text/05-ggml-deterministic-implementation.md` — Full llama.cpp PR #16016 implementation breakdown
- `text/06-sglang-deterministic.md` — SGLang deterministic mode (stub — fetch failed)

## Local Source Code
- `~/installing/ollama/llama.cpp/docs/DETERMINISM.md` — upstream docs
- `~/installing/ollama/llama.cpp/projects/01-deterministic-rmsnorm/` — Phase 1 docs
- `~/installing/ollama/llama.cpp/projects/02-deterministic-matmul/` — Phase 2 docs
- `~/installing/ollama/llama.cpp/projects/03-deterministic-attention/` — Phase 3 docs
- `~/installing/ollama/llama.cpp/tests/test-*-determinism.cpp` — unit tests

## Key URLs
- TML article: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- llama.cpp PR: https://github.com/ggml-org/llama.cpp/pull/16016
- cuBLAS docs: https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility
- Batch-invariant ops: https://github.com/thinking-machines-lab/batch-invariant-ops
- HN discussion: https://news.ycombinator.com/item?id=45200925

## Open Questions
1. **GPU→CPU parity (PRIMARY GOAL):** grind seeds on GPU, verify on CPU
2. Performance cost of deterministic mode on 3090 with qwen3-coder 30B MoE
3. Minimum set of interventions for multi-turn agent replay determinism
4. Can integer-core quantized matmul be made cross-device deterministic?
5. What's the minimum "portable deterministic" mode that preserves most GPU speed?

## Research Goal: Seed-as-Proof
- Mine interesting agent trajectories via seed grinding on GPU (140 tok/s)
- Produce a compact proof: (model_hash, seed, tool_outputs_hash) → transcript_hash
- Anyone with the GGUF file + a CPU can independently verify
- Hash chain is tamper-evident: sha256(chain_{n-1} || content_hash_n)
