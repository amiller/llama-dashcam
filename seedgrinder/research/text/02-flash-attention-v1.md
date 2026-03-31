# FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
**Source:** https://arxiv.org/abs/2205.14135
**PDF:** pdfs/flash-attention-v1.pdf
**Authors:** Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré
**Date:** 2022-05-27 (v1), 2022-06-23 (v2)

## Citation
```bibtex
@article{dao2022flashattention,
  title={FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness},
  author={Dao, Tri and Fu, Daniel Y. and Ermon, Stefano and Rudra, Atri and R{\'e}, Christopher},
  journal={arXiv preprint arXiv:2205.14135},
  year={2022}
}
```

## Abstract
Addresses quadratic time/memory complexity of self-attention. Treats attention as an IO problem — reduces memory transactions between GPU HBM and on-chip SRAM via tiling.

## Key Results
- 15% speedup on BERT-large (seq 512)
- 3× faster on GPT-2 (1K tokens)
- 2.4× on long-range benchmarks (1K-4K)
- Enables sequences up to 64K tokens

## Relevance to Determinism
FlashAttention's tiling strategy is what makes attention fast but also what introduces the batch-invariance problem. The tile boundaries and reduction order depend on sequence length and batch shape. Multi-block accumulation (where partial softmax results are combined across blocks) is the specific mechanism that can break determinism when block counts vary.
