# GPU→CPU Parity: What It Would Take
**Goal:** Grind seeds on GPU at 140 tok/s, verify transcripts on CPU
**Status:** Not yet achieved by anyone (as of 2026-03-27)

## The Prize
If you can prove GPU output = CPU output for a given seed:
- Anyone with the GGUF file and a CPU can verify your transcript
- No GPU required for verification — democratizes proof
- Seed becomes a compact witness: ~4 bytes prove an entire agent trajectory
- Hash chain over (seed, transcript) is tamper-evident and independently verifiable

## Three Barriers to Cross-Device Parity

### Barrier 1: Accumulation Precision
**The biggest problem.** CPU and GPU use different precision for intermediate sums.

CPU path (vec.h:15, ops.cpp:4324):
```c
typedef double ggml_float;  // CPU accumulates in double!
ggml_float sum = 0.0;       // RMSNorm sum in double
```

GPU path (norm.cu:158, vecdotq.cuh:274):
```cuda
float tmp = 0.0f;    // RMSNorm in float
float sumf = 0.0f;   // Q4_K matmul in float
```

Double vs float accumulation means different rounding at every step. Even if the operations are in the same order, the intermediate precision differs.

**Fix options:**
- A) Force CPU to use float accumulators (lose precision, change CPU behavior)
- B) Force GPU to use double accumulators (massive slowdown, 1/32 throughput on consumer GPUs)
- C) Use a numerically stable algorithm that converges to same result regardless of precision (Kahan summation? unlikely to help for matmul)
- D) Accept that parity requires matching precision, and build a "verification mode" for CPU that uses float accumulators

Option D is most promising — a special CPU build flag like `GGML_FLOAT32_ACCUM` that makes CPU behave like GPU.

### Barrier 2: Fast Math and FMA
CUDA builds with `-use_fast_math` (ggml-cuda/CMakeLists.txt:120). This enables:
- FMA fusion (fused multiply-add, one rounding instead of two)
- Potentially unsafe floating-point reassociation
- `__fdividef` and `__fsqrt_rn` instead of IEEE-compliant versions

CPU uses hardware FMA when available (`-DGGML_FMA`, uses `_mm256_fmadd_ps`). FMA computes `a*b + c` with single rounding, which is more precise but gives DIFFERENT bits than separate `a*b` then `+c`.

**Fix options:**
- Disable fast-math on CUDA: remove `-use_fast_math`, add `--fmad=false`
- OR ensure both use FMA with identical semantics
- The FMA difference is subtle: x86 FMA and CUDA FMA should produce the same result for the same inputs (both IEEE 754 compliant), but the SURROUNDING code may differ in how it feeds values to FMA

### Barrier 3: Reduction Order
Even with identical precision and FMA behavior, the ORDER of accumulation must match.

CPU Q4_K dot product (quants.c:1741):
- Processes blocks sequentially, accumulates with SIMD (AVX2/AVX512)
- Horizontal reduction at end (hadd across 256-bit lanes)

GPU Q4_K dot product (vecdotq.cuh):
- Warp-level parallel reduction, then warp shuffle
- Different thread topology than CPU SIMD lanes

Same math, different order. Non-associative float addition means different result.

**Fix options:**
- Force identical reduction tree structure on both backends
- OR: use integer arithmetic for as much of the pipeline as possible (quantized values ARE integers), only converting to float at the final step
- The quantized matmul kernels are promising here: most of the work is integer multiply-accumulate, with float only for scale factors and final dequant

## Strategy: The Integer Core

For quantized models (Q4_K_M, Q8_0, etc.), most of the dot product is integer arithmetic:
1. Extract 4-bit/8-bit integer weights ✓ (deterministic, exact)
2. Multiply by 8-bit quantized activations ✓ (integer multiply, exact)
3. Accumulate integer products ✓ (integer addition, exact if no overflow)
4. Multiply by float scale factors ✗ (HERE is where bits diverge)
5. Accumulate float partial sums ✗ (reduction order matters)

Steps 1-3 are IDENTICAL across any hardware. Steps 4-5 are where parity breaks.

**Key insight:** If you can restructure the computation so that integer accumulation happens FIRST (across as many terms as possible), and the float conversion happens LAST (once per output element), you minimize the surface area for divergence.

This is essentially what the Q8_0 format does — bigger integer accumulators, fewer float scale multiplications.

## Proposed Verification Mode

A new build/runtime flag: `GGML_PORTABLE_DETERMINISTIC`

Requirements:
1. Float32 accumulation on CPU (match GPU)
2. No fast-math on GPU (remove `-use_fast_math`, use `--fmad=false`)
3. Identical reduction tree: process quant blocks in fixed order, accumulate in fixed-width chunks
4. Kahan compensated summation for the float scale accumulation (reduces order-dependence)
5. Identical FP16→FP32 conversion (both use IEEE 754 half-to-float)

Performance cost estimate:
- GPU: removing fast-math costs ~5-10%. FMA disable costs more.
- CPU: float32 accum might actually be FASTER (less precision = less work per element)
- Reduction tree restructuring: unknown, depends on implementation

## What To Test First

Once the deterministic build finishes:
1. Run qwen3-coder 30B on GPU with `--deterministic`, record output hash
2. Run same prompt on CPU with `--deterministic`, compare hash
3. If they differ (expected), identify WHERE they diverge:
   - Compare after RMSNorm only
   - Compare after first matmul only
   - Compare after first attention layer only
4. This tells us which barrier is the primary source of divergence

## Related Work
- NVIDIA's cuBLAS reproducibility docs acknowledge cross-device non-parity
- TML article focuses on batch invariance (same device), not cross-device
- No known work on GPU↔CPU bitwise parity for LLM inference
- This would be novel research if achieved

## The Nuclear Option: Bit-Exact Reference Implementation
Write a single-threaded, pure-C reference implementation that:
- Uses no SIMD, no FMA, no fast-math
- Accumulates in a specified precision with specified rounding
- Processes elements in a canonical order
- Is painfully slow but produces the REFERENCE output

Then prove that both GPU and CPU deterministic modes match this reference. This is how cryptographic implementations are verified (test vectors from reference implementation).
