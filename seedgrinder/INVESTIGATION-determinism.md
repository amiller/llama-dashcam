# Investigation Plan: Exact Reproducibility on RTX 3090

## Current State (2026-03-27)
- GPU-to-GPU reproducibility works **within a warm session** (same `cache_n`)
- GPU-to-GPU fails **across sessions** (different `cache_n` = different batch sizes = different kernel paths)
- GPU-to-CPU never matches (different architectures)
- Root cause identified: **batch invariance failure** — different `prompt_n` values trigger different CUDA kernel selections with different floating-point accumulation orders

## Key Reference: llama.cpp PR #16016 (GGML_DETERMINISTIC)
- **Status**: Draft, not merged as of March 2026
- **What it does**: Adds `--deterministic` flag and `GGML_DETERMINISTIC=1` env var
- **Fixes our exact problem**: KV-cache padding ensures chunked prefill matches one-shot prefill
- **Kernel rewrites**: RMSNorm, MatMul (FP32 accumulation, fixed tiling), Attention (stable softmax), MoE mul_mat_id, KV-cache layout
- **Tested on**: A4000 and RTX 2000E Ada (NOT 3090 yet)

## Investigation Steps

### Phase 1: Test PR #16016 on our 3090
1. Fetch the PR branch: `git fetch origin pull/16016/head:deterministic`
2. Build with `-DGGML_DETERMINISTIC=ON`
3. Run with `--deterministic` flag
4. Re-run our cache_n experiment: does cold (prompt_n=15) now match warm (prompt_n=1)?
5. Re-run seedgrinder across multiple server restarts: do GPU hashes match?
6. Measure performance cost on 3090 (the PR reports numbers for A4000)

### Phase 2: Characterize our specific non-determinism
1. Log the exact CUDA kernels selected per request (set `CUDA_LAUNCH_BLOCKING=1`)
2. Compare kernel traces between cache_n=0 and cache_n=17 runs
3. Identify which kernel diverges first (likely attention or matmul)
4. Test with `--flash-attn` on vs off — does it affect determinism?
5. Test with KV cache quantization (q8_0) — does it affect determinism?

### Phase 3: Cross-session reproducibility
1. Build deterministic llama.cpp
2. Grind 100 seeds, record GPU hashes
3. Restart server, grind same 100 seeds
4. Compare — should now match if PR #16016 works
5. Record the full manifest: llama.cpp commit, CUDA version, driver version, GPU model, build flags

### Phase 4: Cross-build reproducibility
1. Can we reproduce between our current build (b8457) and a new deterministic build?
2. What about between Ollama's llama.cpp fork and upstream?
3. Document exact build recipe for reproducibility

### Phase 5: Proof format finalization
1. Manifest must include: model_hash, seed, temperature, cache_n (or "deterministic mode"), llama.cpp_commit, CUDA_version, driver_version, GPU_model
2. Verification: same manifest + same model GGUF → same output hash
3. Compact proof: ~200 bytes/turn, verifiable on same hardware

## Performance Budget
From the research:
- EigenAI: <2% overhead (same GPU model, custom kernels on llama.cpp)
- SGLang: ~34% overhead (batch-invariant kernels)
- PR #16016: unknown on 3090, needs measurement
- Our current speed: 139-155 tok/s on qwen3-coder 30B
- Acceptable overhead: up to ~30% (still >100 tok/s)

## Dependencies
- llama.cpp source: `~/installing/ollama/llama.cpp/` (already cloned)
- CUDA 13.0 toolkit + driver 580.126.09 (already installed)
- Build tools: cmake, ninja (check availability)
- PR #16016 branch (need to fetch)

## Success Criteria
- [ ] Same seed produces same hash across server restarts
- [ ] Same seed produces same hash regardless of cache_n
- [ ] Overhead < 30% on RTX 3090
- [ ] Grind → verify cycle works end-to-end without warm-up hack
- [ ] Manifest format includes all hidden variables
