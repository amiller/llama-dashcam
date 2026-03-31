# FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning
**Source:** https://arxiv.org/abs/2307.08691
**PDF:** pdfs/flash-attention-v2.pdf
**Author:** Tri Dao
**Date:** 2023-07-17

## Citation
```bibtex
@article{dao2023flashattention2,
  title={FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning},
  author={Dao, Tri},
  journal={arXiv preprint arXiv:2307.08691},
  year={2023}
}
```

## Abstract
FlashAttention-1 reached 25-40% of theoretical peak FLOPs. FA-2 improves via:
1. Reduce non-matmul FLOPs
2. Parallelize across thread blocks even for a single head
3. Better warp work distribution to minimize shared memory communication

Achieves 50-73% theoretical max FLOPs/s on A100. Training: 225 TFLOPs/s per A100 (72% MFU).

## Relevance to Determinism
FA-2's cross-block parallelization for single heads is exactly the mechanism that GGML deterministic mode disables. The "parallelize across thread blocks" optimization requires multi-block accumulation — combining partial results from different blocks. In deterministic mode, llama.cpp forces `parallel_blocks=1` and disables `stream_k`, reverting to single-block reduction at the cost of throughput.
