# Defeating Nondeterminism in LLM Inference
**Source:** https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
**Author:** Horace He, Thinking Machines Lab
**Date:** 2025-09-10
**DOI:** 10.64434/tml.20250910

## Citation
```bibtex
@article{he2025nondeterminism,
  author = {Horace He and Thinking Machines Lab},
  title = {Defeating Nondeterminism in LLM Inference},
  journal = {Thinking Machines Lab: Connectionism},
  year = {2025},
  note = {https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/},
  doi = {10.64434/tml.20250910}
}
```

## Key Results

- Temperature=0 with Qwen3-235B: 80 unique completions out of 1000 runs
- First divergence at token 103 (992 → "Queens, New York", 8 → "New York City")
- With batch-invariant kernels: 1000/1000 identical
- Performance cost: 26s → 42s (optimized deterministic) for 1000 sequences

## Core Argument

The conventional explanation ("GPU concurrency + floating-point non-associativity") is incomplete. The forward pass IS run-to-run deterministic — there are NO atomic adds in the LLM forward pass. The real culprit is **batch invariance failure**: kernels produce different results for the same row when batch size changes.

Since inference servers batch dynamically based on load, the batch size varies nondeterministically → different numerics → different tokens.

## Floating-Point Non-Associativity

`(a + b) + c ≠ a + (b + c)` in IEEE 754. Summing an array in different orders yields 102 unique results.

## Why Kernels Add in Different Orders

NOT because of atomic adds. Modern GPU kernels use tree reductions and semaphores that maintain fixed reduction order within a run. The problem is that kernel SELECTION and TILING changes with batch size.

## Three Operations That Need Fixing

### 1. RMSNorm
`x * rsqrt(mean(x², dim=-1)) * weight`

Data-parallel strategy: one batch element per core. Reduction order fixed per row. Problem: small batches leave cores idle, tempting split-reductions that break invariance. Solution: accept perf degradation for small batches.

### 2. Matrix Multiplication
Standard: chunk output into 2D tiles assigned to cores.

**Split-K problem:** When batch dims are small, Split-K parallelizes along the reduction dimension. Different batch sizes → different Split-K configs → different reduction order.

**Solution:** Fixed tile sizes and kernel configs across all batch sizes. ~20% perf loss vs cuBLAS.

### 3. Attention
Reduces across BOTH feature and sequence dimensions. Plus: chunked prefill, prefix caching change the batch shape.

**Critical:** A token's reduction order must NOT depend on how many other tokens from its sequence are processed simultaneously.

**Split-KV strategies:**
- **Fixed # splits (FlashDecoding):** Divides KV evenly based on parallelism needs → batch-dependent → BREAKS invariance
- **Fixed size splits:** Each split has constant size, varying count → batch-INVARIANT

**Solution:** Update KV cache and page table BEFORE attention kernel. Consistent layout regardless of batch size.

## RL Application (On-Policy Training)

Different numerics between training and inference implicitly converts on-policy RL to off-policy RL. With deterministic inference:
- True on-policy: KL-divergence stays flat at 0
- Without: reward collapses around step 318 from policy divergence
- With off-policy correction: ~0.001 KL-divergence, stable but not perfect

## Code
- Batch-invariant kernels: `thinking-machines-lab/batch-invariant-ops`
- vLLM integration via FlexAttention backend
