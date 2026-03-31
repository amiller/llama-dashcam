# llama-dashcam

Deterministic LLM inference for verifiable agent replay. Given the same `(model, prompt, seed, temperature)`, produce bitwise-identical output across runs — and verify it on CPU.

Built on a patched [llama.cpp fork](https://github.com/amiller/llama_reproducible) with 26 divergence fixes across transcendentals, quantization, attention, RoPE, and GDN operators.

## Status

CPU-GPU bitwise parity verified on RTX 3090 (SM86) for 5 models. Prefill runs at ~129 tok/s for 27B models (10x slower than stock MMA tensor cores) due to matmul being forced through mmvq-4col instead of tensor cores. Generation speed is unaffected. Small models (3B) are practical at ~640 tok/s with dp4a.

## Quick start

```bash
# Build the patched llama.cpp
./build.sh

# Run deterministic inference
GGML_DETERMINISTIC=1 llama.cpp/build-unified/bin/llama-server \
  -m /path/to/model.gguf -ngl 99

# Verify on CPU
llama.cpp/build-det-cpu/bin/llama-server \
  -m /path/to/model.gguf
```

## Repo layout

```
tools/det-diag/     tensor-level hash comparison (GPU vs CPU)
benchmarks/         deterministic benchmarks + results
seedgrinder/        earlier seed-grinding experiments + research notes
dashcam/            Nix-based Docker image for reproducible verifier
findings/           handoff docs + investigation notes
build.sh            clone fork + cmake builds
```

## Verified models

| Model | Quant | Tensors matched |
|-------|-------|-----------------|
| Qwen2.5-3B | Q4_K_M | 4924/4924 |
| Llama-3.2-3B | IQ4_XS | 3500/3500 |
| Qwen3.5-4B | IQ4_XS | 368/7332 (Mamba diverges, transformer ops perfect) |
| Qwen3.5-27B | IQ4_XS | Verified, slow prefill |

## How it works

`GGML_DETERMINISTIC=1` env var at runtime switches matmul dispatch from MMA tensor cores to mmvq-4col (per-column dot products via integer ALU). All transcendental functions use portable implementations that compile to identical PTX on SM86. CPU verifier uses matching shadow dot-product functions for bitwise parity.

The bottleneck is matmul — 97% of deterministic prefill time. Tensor cores (MMA) use proprietary accumulation that can't be CPU-shadowed.
