# Deterministic LLM Inference: Research Reference

Compiled 2026-03-26. Six articles covering the state of deterministic/reproducible LLM inference.

---

## 1. Defeating Nondeterminism in LLM Inference

- **URL:** https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- **Author/Org:** Horace He, Thinking Machines Lab
- **Date:** September 10, 2025

### Summary

The article dismantles the common belief that GPU concurrency plus floating-point rounding is the root cause of LLM inference nondeterminism. While floating-point non-associativity (`(a+b)+c != a+(b+c)`) is real, most LLM forward passes contain no atomic operations -- standard matmuls demonstrate bitwise repeatability despite GPU parallelism. The actual culprit is **batch invariance failure**: inference server load varies nondeterministically, which determines batch size, and non-batch-invariant kernels produce different outputs at different batch sizes.

The authors implement batch-invariant replacements for three critical kernel families. For **RMSNorm**, they use data-parallel strategies assigning each batch element to separate cores, accepting a performance hit at small batch sizes. For **matrix multiplication**, they fix kernel configurations (tile sizes, tensor-core instructions) across all batch sizes, achieving ~80% of cuBLAS throughput. For **attention**, they update KV cache layout before the kernel runs and use a "fixed split-size" strategy (consistent chunk size regardless of total tokens), requiring FlexAttention modifications.

Testing Qwen3-235B at temperature 0 on 1000 identical prompts produced 80 unique completions with standard inference -- divergence began at token 103. With batch-invariant kernels, all 1000 completions were identical. Performance cost: vLLM default 26s, unoptimized deterministic 55s, improved attention 42s (~61.5% slowdown).

A key application: true on-policy RL training. Without deterministic inference, training collapsed mid-run because the sampler and trainer produced different logits for the same inputs. With bitwise-identical outputs, KL-divergence stayed flat at 0 and training progressed smoothly.

### Key Insights

- Batch invariance, not run-to-run randomness, is the primary nondeterminism source
- Individual kernels can be deterministic while the system appears nondeterministic
- ~80% cuBLAS throughput is achievable with deterministic matmul
- Enables true on-policy RL (no off-policy correction needed)
- Open-sourced as `batch_invariant_ops` library

---

## 2. Towards Deterministic Inference in SGLang and Reproducible RL Training

- **URL:** https://lmsys.org/blog/2025-09-22-sglang-deterministic/
- **Author/Org:** LMSYS / SGLang Project
- **Date:** September 22, 2025
- **Note:** Site returns 403 to automated fetching; content reconstructed from web search, GitHub issue #10278, and social media announcements.

### Summary

Building on Thinking Machines Lab's batch-invariant operators, the SGLang team integrated deterministic inference into their high-throughput serving engine while maintaining compatibility with chunked prefill, CUDA graphs, radix cache, and non-greedy sampling. This is significant because SGLang is a production inference engine -- proving determinism works in a real serving stack, not just a research prototype.

For attention backends, they implemented determinism across three backends: FlashInfer (using `fixed_split_size` and `disable_kv_split` arguments from batch-invariant FA2 kernels), FlashAttention-3 (fixing `num-splits` to 1), and Triton. They also integrated batch-invariant Triton kernels for mean, log-softmax, and matmul operations. For tensor parallelism, they implemented deterministic all-reduce kernels for both NVIDIA and AMD GPUs (though Blackwell TP4 remains unsolved).

To extend determinism beyond greedy decoding (temperature > 0), SGLang introduces `multinomial_with_seed`: instead of relying on `torch.multinomial`, it perturbs logits with Gumbel noise generated from a seeded hash function, making sampling reproducible.

Performance overhead averages **34.35%** slowdown across FlashInfer and FA3 backends -- substantially better than TML's reported 61.5%. With CUDA graphs enabled, they achieve 2.8x speedup over the minimal integration. Model support includes Qwen3 (dense and MoE) and DeepSeek v3. Outstanding work includes FP8 quantization, DP attention, expert parallelism, and speculative decoding.

A deterministic test suite verifies consistency under three conditions: same prompt across varying batch sizes, mixed prompt types within the same batch, and prompts derived from the same long text with different prefix lengths.

### Key Insights

- 34.35% average slowdown (vs TML's 61.5%) in a production engine
- CUDA graphs provide 2.8x speedup for deterministic mode
- Seeded Gumbel noise enables deterministic non-greedy sampling
- Tensor parallelism determinism requires custom all-reduce kernels
- Radix cache + determinism is partially solved (FA3/Triton, FlashInfer pending)

---

## 3. Solving Reproducibility Challenges in Deep Learning and LLMs: Our Journey

- **URL:** https://www.ingonyama.com/post/solving-reproducibility-challenges-in-deep-learning-and-llms-our-journey
- **Author/Org:** Ingonyama (ICICLE research platform)
- **Date:** September 22, 2024

### Summary

Ingonyama approaches reproducibility from a zero-knowledge proof (ZKP) angle: if you want to prove an LLM produced a specific output, inference must be deterministic and verifiable. They document a systematic journey through increasingly aggressive interventions on llama.cpp.

Their first attempt used standard PyTorch reproducibility flags: setting seeds across Python/NumPy/PyTorch/CUDA, disabling TF32, enforcing `torch.use_deterministic_algorithms(True)`, and disabling cuDNN auto-tuning. Result: models still produced different outputs across RTX 3090, RTX 4080, and NVIDIA L4. Framework-level controls are insufficient.

Their second attempt tried GGUF quantization, expecting integer-based computation to eliminate floating-point issues. This also failed because normalization layers (LayerNorm) remain in floating-point, and weights undergo dequantization during inference, reintroducing float operations. Quantization is necessary but not sufficient.

The breakthrough came from rewriting CUDA GEMM kernels. They discovered that cuBLAS generates different instructions per target architecture, producing ~1e-4 error margins across platforms -- small per-operation but catastrophic in autoregressive decoding where each token depends on the previous one. Their solution: restrict computations to CUDA cores (not architecture-specific Tensor cores) and carefully control operation ordering. This achieved **identical outputs** across all three test GPUs.

Performance cost: prompt processing dropped from 302 to 43 tokens/second (~7x slower). Text generation maintained 44-45 tok/s (comparable to baseline). Validated across seven models including Llama 2 7B, Mistral 7B Instruct, Mixtral 8x7B, and Meta-Llama-3-8B.

### Key Insights

- Cross-architecture reproducibility requires avoiding Tensor cores entirely
- cuBLAS generates architecture-specific instructions causing ~1e-4 error per op
- Quantization fails for determinism when normalization layers stay in float
- Prompt processing takes the major performance hit; generation speed is preserved
- Motivated by ZKP verification of AI inference

---

## 4. Deterministic Inference Is Here: How EigenAI Makes Every AI Output Verifiable

- **URL:** https://blog.eigencloud.xyz/deterministic-ai-inference-eigenai/
- **Author/Org:** EigenCloud / EigenAI
- **Date:** January 23, 2026

### Summary

EigenAI targets the crypto/Web3 verification use case: proving that an AI agent actually ran the model it claims to have run and produced the output it claims to have produced. Their system achieves bit-exact deterministic inference on production GPUs with under 2% performance overhead -- a striking claim compared to the 34-62% slowdowns reported by TML and SGLang. They report 100% reproducibility across 10,000 test runs.

The architecture enforces three layers of control. At the **hardware layer**, single-architecture policies require operators and verifiers to use identical GPU models (A100 or H100) -- cross-architecture runs produced 0% consistency. At the **math libraries layer**, custom kernel implementations replace cuBLAS and cuDNN, eliminating atomic operations and non-associative accumulation while maintaining 95-98% of standard cuBLAS throughput. At the **inference engine layer**, they build on llama.cpp with disabled dynamic optimizations, using fixed-seed PRNGs with canonical iteration ordering.

The verification model is optimistic: operators publish encrypted results to EigenDA (a data availability layer). Verifiers can challenge results within a dispute window by re-executing inference in trusted execution environments. Because execution is deterministic, verification is a simple byte-level comparison. Mismatches trigger economic penalties through stake slashing.

Target applications are "sovereign agents" -- prediction market arbiters, autonomous trading systems, auditable research tools, and verifiable game AI. The framing is that deterministic inference is a prerequisite for AI agents that control real resources.

### Key Insights

- Claims <2% overhead (but requires same GPU model for operator and verifier)
- 95-98% cuBLAS throughput with custom deterministic kernels
- Optimistic verification: only re-execute on challenge, not every request
- Built on llama.cpp, not a custom engine
- Cross-architecture determinism is explicitly not attempted (0% success rate)

---

## 5. Trustworthy AI Agents: Deterministic Replay

- **URL:** https://www.sakurasky.com/blog/missing-primitives-for-trustworthy-ai-part-8/
- **Author/Org:** Andrew Stevens, Sakura Sky
- **Date:** November 20, 2025
- **Series:** Part 8 of 17 in "The Missing Primitives for Trustworthy AI Agents"

### Summary

This article takes a fundamentally different angle from the others: rather than making LLM inference itself deterministic, it proposes **deterministic replay** of agent execution by recording and replaying all nondeterministic inputs. The problem framing is that debugging agent failures in production is nearly impossible because you can't reproduce the exact sequence of LLM calls, tool responses, timing, and configuration that led to the failure.

Stevens identifies six sources of agent nondeterminism: LLM sampling variability, tool nondeterminism (APIs return different results each call), system clock dependency, data drift, concurrency in multi-agent environments, and configuration drift (prompts/templates evolving). His solution is seven primitives.

**Structured Execution Trace** captures every agent action as an append-only event (event sourcing pattern) in JSONL format -- LLM interactions, tool invocations, intermediate decisions, model parameters, timestamps. **Stable Model and Tool Metadata** records execution signatures (model version hashes, decode parameters, safety settings, tool versions). **Replay Engine** transforms recorded traces into deterministic simulations with guaranteed event ordering, cursor state management, and exhaustion detection (fails loudly if agent attempts unrecorded operations). **Deterministic Stubs** replace live LLM and tool clients with trace-backed replayers. **Deterministic Agent Harness** provides a unified execution environment supporting both record and replay modes via dependency injection -- agent code runs unchanged in both modes. **Governance Integration** links replay to audit logs, kill switches, identity attestation, and policy evaluation. **Deterministic Regression Testing** uses historical traces as golden-file baselines.

A critical design requirement: LLM outputs determining tool calls must be fully structured (JSON, Pydantic models) rather than free-form text, to prevent parsing-induced nondeterminism. Clock virtualization is required for time-dependent logic.

### Key Insights

- Complementary to kernel-level determinism: works even with nondeterministic LLMs
- Event sourcing pattern adapted for agent debugging
- Requires structured output formats to prevent parsing nondeterminism
- Agent code must be identical in record and replay modes (divergence = real bug)
- Enables regression testing of agent behavior against golden traces
- Part of a 17-part governance framework (not just an engineering convenience)

---

## 6. How to Get Consistent and Reproducible LLM Outputs in 2025

- **URL:** https://www.keywordsai.co/blog/llm_consistency_2025
- **Author/Org:** Keywords AI (now Respan AI)
- **Date:** 2025 (exact date unavailable)
- **Note:** Site is client-rendered; content reconstructed from web search results.

### Summary

This is a practitioner-oriented guide covering reproducibility techniques across major LLM providers and self-hosted inference stacks. The article addresses a common developer frustration: even with temperature set to 0, different providers and engines produce inconsistent outputs for identical inputs.

The guide covers provider-specific approaches. **OpenAI** exposes a `seed` parameter in Chat Completions that helps repeat outputs when all inputs and parameters are identical, but it's best-effort rather than guaranteed. **Google Vertex AI** also offers a seed parameter, documented as best-effort with no hard guarantee. **vLLM** provides seeds plus scheduling controls for self-hosted deployments (`temperature=0, top_p=1, seed=42`), with guidance to disable multiprocessing in V1 for full determinism. **SGLang** is noted as optimized for speed, with documentation acknowledging that results may differ even at temperature=0 due to dynamic batching and prefix caching. **llama.cpp** exposes a seed parameter; for strict greedy decoding, the recommended approach is a single top-k sampler with k=1.

The article contextualizes these provider-specific knobs within the deeper problem identified by Thinking Machines Lab: batch invariance. Cloud APIs and self-hosted stacks show run-to-run drift due to sampling randomness, batching/scheduling variation, and numeric quirks. Temperature=0 reduces variance but doesn't guarantee identical outputs across different stacks. The three kernels that matter most for batch invariance are RMSNorm, matmul, and attention.

### Key Insights

- Practical provider-by-provider reference (OpenAI, Vertex, vLLM, SGLang, llama.cpp)
- All major providers offer seed parameters but none guarantee determinism
- Temperature=0 is necessary but not sufficient
- Batch invariance (RMSNorm, matmul, attention) is the deeper fix
- llama.cpp: use top-k with k=1 for strictest greedy decoding

---

## 7. LLM-42: Enabling Determinism in LLM Inference with Verified Speculation

- **URL:** https://arxiv.org/abs/2601.17768
- **Author/Org:** Microsoft Research
- **Date:** January 2026

### Summary

LLM-42 takes a scheduling approach rather than a kernel-rewriting approach. The core insight: instead of making every kernel deterministic (expensive), run the fast non-deterministic path and then verify results against a deterministic reference. If they match, accept. If not, rollback and re-execute deterministically.

The system uses "verified speculation" — normal inference produces tokens speculatively, then a verification pass with fixed-shape batches checks correctness. Because most tokens are high-confidence (the model is "sure"), over 50% of requests complete without any rollback needed. This makes the amortized overhead very low.

Performance: at 10% deterministic traffic, overhead is within 1-2% of the non-deterministic baseline. At 100% deterministic traffic, only 6% slower on ShareGPT benchmarks. Tested on 4x H100 PCIe 80GB. Implemented on SGLang.

### Key Insights

- Verify-rollback is cheaper than making everything deterministic upfront
- >50% of requests need zero rollbacks
- 6% overhead at 100% deterministic traffic (best reported in the literature)
- Scheduling-layer solution — doesn't require kernel modifications
- Works with existing non-deterministic kernels

---

## 8. llama.cpp PR #16016: GGML_DETERMINISTIC Mode (Draft)

- **URL:** https://github.com/ggml-org/llama.cpp/pull/16016
- **Author:** @creatorrr
- **Date:** 2025-2026 (draft, not yet merged)

### Summary

A comprehensive deterministic mode for llama.cpp's GGML backend. Adds both build-time (`-DGGML_DETERMINISTIC=ON`) and runtime (`--deterministic` flag or `GGML_DETERMINISTIC=1` env var) controls.

Rewrites five kernel families for batch invariance: RMSNorm (fixed per-row reduction), MatMul for FP16/BF16 (fixed tiling, no split-K, FP32 accumulation), Attention (stable softmax, unified KV path), MoE mul_mat_id (sequential per-token), and KV-cache (aligned/padded layout so chunked vs one-shot prefill are identical).

Works with quantized K/V (q4_0, q8_0). Tested on A4000 and RTX 2000E Ada. Still a draft as of March 2026.

### Key Insights

- Would bring batch-invariant determinism directly into llama.cpp
- Build flag + runtime flag design (opt-in, no overhead when disabled)
- Covers MoE models (mul_mat_id) which other approaches haven't addressed
- KV-cache padding ensures chunked prefill matches one-shot prefill
- Not yet merged — the single-GPU single-user case already works without it

---

## 9. Related GitHub Issues

- **Ollama #3775** — "Achieving Deterministic Output" — community discussion confirming seed+temp=0 works for single-user but breaks with parallel slots
- **Ollama #5321** — "Inconsistent outputs despite seed" — traced to OLLAMA_NUM_PARALLEL > 1
- **Ollama #12559** — Non-deterministic structured output (grammar mode bug)
- **llama.cpp #2838** — CUDA non-determinism discussion
- **llama.cpp #1340** — cuBLAS non-determinism for long prompts

---

## Cross-Article Synthesis

### The Nondeterminism Stack

| Layer | Source | Fix |
|-------|--------|-----|
| Sampling | Temperature, random seeds | Seed parameter or greedy decoding |
| Kernel | Floating-point non-associativity in reductions | Batch-invariant kernels (fixed split sizes, deterministic ordering) |
| Architecture | cuBLAS generates different instructions per GPU arch | CUDA-core-only kernels or same-GPU-model enforcement |
| Batching | Variable server load changes batch size | Batch-invariant operators |
| Framework | cuDNN autotuning, TF32, non-deterministic algorithms | PyTorch flags (necessary but insufficient alone) |
| Agent | Tool responses, clock, config drift | Deterministic replay with event sourcing |

### Performance Cost Spectrum

| Approach | Overhead | Constraint |
|----------|----------|------------|
| EigenAI (llama.cpp) | <2% claimed | Same GPU model required |
| SGLang (batch-invariant) | ~34% avg | Same architecture |
| Thinking Machines Lab | ~62% | Same architecture |
| Ingonyama (CUDA-core only) | ~7x prompt, ~0% gen | Cross-architecture works |

### Key Consensus Points

1. **Temperature=0 is not determinism.** Every article agrees on this.
2. **Floating-point non-associativity is the root cause** at the numerical level.
3. **Batch invariance is more important than run-to-run determinism** for serving.
4. **Cross-architecture determinism requires giving up Tensor cores** (Ingonyama) or is simply not attempted (EigenAI, TML, SGLang).
5. **The killer app is RL training** -- deterministic inference enables true on-policy training without off-policy correction.
6. **Agent-level replay is complementary** to kernel-level determinism and works even with nondeterministic providers.
