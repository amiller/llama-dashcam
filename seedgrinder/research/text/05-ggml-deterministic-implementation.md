# GGML Deterministic Mode Implementation
**Source:** llama.cpp PR #16016 — https://github.com/ggml-org/llama.cpp/pull/16016
**Author:** creatorrr (Diwank Singh Tomer)
**Status:** Open (as of 2026-03-27)
**Local checkout:** ~/installing/ollama/llama.cpp/ (branch with deterministic patches)

## Overview
Three-phase implementation of deterministic numerics for llama.cpp/ggml, targeting bitwise-identical inference across runs with the same seed/config on the same hardware.

## Architecture

### Central Toggle
```c
// ggml/src/ggml.c
bool ggml_is_deterministic(void) {
    // Returns true if built with -DGGML_DETERMINISTIC=ON
    // OR if env GGML_DETERMINISTIC is set to truthy value
    // Cached on first read to avoid hot-path overhead
}
```

Three activation methods:
1. Build-time: `-DGGML_DETERMINISTIC=ON`
2. Runtime env: `GGML_DETERMINISTIC=1`
3. CLI: `--deterministic` (sets env var)

## Phase 01: RMSNorm (All Backends)
Already batch-invariant — per-row reductions stay within single block/workgroup. Phase formalized this, added tests, documented the guarantee. No code changes to kernels needed.

## Phase 02: MatMul (CUDA)
### What Changes
- cuBLAS GEMM bypassed entirely (including batched/strided variants)
- `mmvf_det` kernel: fixed 8-column tiling, sequential left→right
- MoE (`mul_mat_id`): sequential per-token/slot, F16/BF16 promoted to F32

### Why cuBLAS Must Go
cuBLAS selects algorithms at runtime based on matrix shape, including Split-K which parallelizes along the reduction dimension. Different batch sizes trigger different algorithm choices → different reduction orders → different bits.

### Key Code Path
```
ggml_cuda_mul_mat() [ggml-cuda.cu:2046]
  → if ggml_is_deterministic() && !quantized && F32 dst:
      → ggml_cuda_op_mul_mat_mmvf_det()  [mmvf.cu]
  → if ggml_is_deterministic():
      → disable use_batched_cublas_{f16,bf16,f32}
```

## Phase 03A: Attention (CUDA)
### What Changes
- `parallel_blocks = 1` (no multi-block accumulation)
- `stream_k = false` (no cross-block combines)
- Deterministic dispatcher routes to vec/tile kernels

### Why Multi-Block Breaks Determinism
FlashAttention-2 parallelizes across thread blocks for a single head. Each block computes partial softmax + partial output. A final combine step sums them. The number of blocks and their boundaries depend on sequence length → changing seq length changes reduction order.

### Key Code Path
```
launch_fattn() [fattn-common.cuh:839]
  → if ggml_is_deterministic():
      parallel_blocks = 1
      stream_k disabled
```

## Phase 03B: Extended Coverage
- Quantized K/V: vec kernels for D=128 with q4_0/q4_0, q8_0/q8_0
- Special head sizes D∈{80,96,112}: F16 tile path (single-column, slower)
- MMA prototype: opt-in via `GGML_DETERMINISTIC_ATTENTION_ALLOW_MMA=1`

## Phase 03C: KV-Cache Invariance
THE critical piece for cross-session determinism.

### The Problem
Same token sequence produces different logits depending on:
1. Single-shot prefill (cold cache) — all tokens at once
2. Incremental decode (warm cache) — one token at a time with prefix reuse

Why: KV cache length affects attention reduction shape. Unpredictable padding → different tail-block sizes → different reduction.

### The Fix
```c
// llama-kv-cache.cpp:2007
if (ggml_is_deterministic()) {
    return 256u;  // Fixed padding, always multiple of FATTN_KQ_STRIDE
}
```

Plus: mask padding to `GGML_KQ_MASK_PAD` (64), graph validation that aborts if constraints aren't met.

### Guarantee
Logits at position P are bitwise-identical whether computed via single-shot prefill to P or incremental decode to P.

## Debug Environment Variables
- `GGML_DETERMINISTIC=1` — master switch
- `GGML_DETERMINISTIC_ATTENTION_FORCE_VEC=1` — force vec path
- `GGML_DETERMINISTIC_ATTENTION_FORCE_TILE=1` — force tile path
- `GGML_DETERMINISTIC_ATTENTION_ALLOW_MMA=1` — opt-in MMA for special heads
- `GGML_DET_ATTENTION_DISABLE_TILE_80_96_112=1` — prevent slow fallback

## Test Infrastructure
- `test-rmsnorm-determinism.cpp` — batch invariance B∈{1,3,8,32}
- `test-matmul-determinism.cpp` — cross-run + batch invariance, F32/F16/BF16
- `test-attention-determinism.cpp` — FA cross-run, masks/ALiBi/sinks/GQA
- `test-kvcache-invariance.cpp` — single-shot vs incremental, D∈{64,128,256}

## What's NOT Guaranteed
- Cross-device parity (different GPU → different bits)
- Cross-driver parity (driver update → maybe different bits)
- Non-CUDA backends (Metal/Vulkan/HIP attention not ported yet)
- Performance parity (~20% matmul overhead, attention throughput reduced)
