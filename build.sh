#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LLAMA_DIR="$SCRIPT_DIR/llama.cpp"

if [ ! -d "$LLAMA_DIR" ]; then
  echo "Cloning llama_reproducible..."
  git clone -b deterministic git@github.com:amiller/llama_reproducible.git "$LLAMA_DIR"
else
  echo "llama.cpp already exists, pulling latest..."
  cd "$LLAMA_DIR" && git pull && cd "$SCRIPT_DIR"
fi

echo "Building unified (GPU + CPU, runtime det toggle)..."
cmake -B "$LLAMA_DIR/build-unified" -S "$LLAMA_DIR" \
  -DGGML_CUDA=ON -DGGML_CPU_REPACK=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA_DIR/build-unified" -j$(nproc)

echo "Building CPU verifier..."
cmake -B "$LLAMA_DIR/build-det-cpu" -S "$LLAMA_DIR" \
  -DGGML_CUDA=OFF -DGGML_CPU_REPACK=ON -DGGML_DETERMINISTIC=ON \
  -DCMAKE_C_FLAGS="-mfma" -DCMAKE_CXX_FLAGS="-mfma" -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA_DIR/build-det-cpu" -j$(nproc)

echo "Done. Run with:"
echo "  GGML_DETERMINISTIC=1 $LLAMA_DIR/build-unified/bin/llama-server -m MODEL -ngl 99"
