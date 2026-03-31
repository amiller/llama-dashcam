# cuBLAS Results Reproducibility
**Source:** https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility
**Retrieved:** 2026-03-27

## Default Guarantee
cuBLAS guarantees bit-wise reproducibility across runs WHEN:
- Same toolkit version
- Same GPU architecture
- Same number of SMs

## What Breaks Determinism

### 1. Multi-Stream Execution
When multiple CUDA streams run concurrently, cuBLAS may select different internal implementations to optimize overall throughput. Different algorithms → different reduction orders → different results.

### 2. Fixed-Point Emulation Fallback
FP64 emulation needs workspace memory via `cudaMallocAsync()`. If allocation fails, falls back to non-emulated routines → non-deterministic.

### 3. Atomics Mode
`cublas<t>symv()` and `cublas<t>hemv()` have faster paths using atomic operations. Results NOT guaranteed bit-wise reproducible when atomics are used.

## Restoring Determinism
- Provide separate workspace per stream: `cublasSetWorkspace()`
- One cuBLAS handle per stream
- Use `cublasLtMatmul()` with user-owned workspace
- Set `CUBLAS_WORKSPACE_CONFIG=:16:8` or `:4096:8`

## Relevance to GGML
The llama.cpp deterministic mode takes the nuclear option: bypass cuBLAS entirely for matmul. This avoids ALL of the above issues — no algorithm selection variance, no workspace issues, no atomics. The cost is ~20% throughput loss on some shapes, since the custom `mmvf_det` kernel can't match cuBLAS's optimized algorithm zoo.
