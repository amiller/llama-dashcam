#!/bin/bash
# Verify deterministic LLM output on CPU
# Usage: ./verify.sh --model model.gguf --seed 42 --prompt "..." --temp 0.7 [--expected-hash abc123]
set -euo pipefail

LLAMA_DIR="${LLAMA_DIR:-/home/amiller/installing/ollama/llama.cpp/build/bin}"
CLI="$LLAMA_DIR/llama-completion"

MODEL="" SEED=42 PROMPT="" TEMP=0.7 MAX_TOKENS=128 CTX=4096 EXPECTED=""

while [[ $# -gt 0 ]]; do
  case $1 in
    --model|-m) MODEL="$2"; shift 2;;
    --seed|-s) SEED="$2"; shift 2;;
    --prompt|-p) PROMPT="$2"; shift 2;;
    --temp|-t) TEMP="$2"; shift 2;;
    --max-tokens|-n) MAX_TOKENS="$2"; shift 2;;
    --ctx|-c) CTX="$2"; shift 2;;
    --expected-hash) EXPECTED="$2"; shift 2;;
    *) echo "Unknown: $1"; exit 1;;
  esac
done

[[ -z "$MODEL" || -z "$PROMPT" ]] && { echo "Need --model and --prompt"; exit 1; }

output=$({ echo "" | $CLI -m "$MODEL" -p "$PROMPT" \
  --seed "$SEED" --temp "$TEMP" --n-predict "$MAX_TOKENS" --ctx-size "$CTX" \
  -ngl 0 --threads 4 2>/dev/null || true; } | \
  awk '/^assistant$/{f=1; next} f && /^>/{exit} f{print}' | sed '/^$/d')

hash=$(printf '%s' "$output" | sha256sum | cut -d' ' -f1)

echo "$output"
echo ""
echo "--- seed=$SEED temp=$TEMP hash=${hash:0:16} ---"

if [[ -n "$EXPECTED" ]]; then
  if [[ "${hash:0:${#EXPECTED}}" == "$EXPECTED" ]]; then
    echo "PASS"
  else
    echo "FAIL: expected ${EXPECTED:0:16} got ${hash:0:16}"
    exit 1
  fi
fi
