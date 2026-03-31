#!/bin/bash
# Docker entrypoint for seedgrinder verification
set -euo pipefail

CLI="/usr/local/bin/llama-completion"
MODEL="" SEED=42 PROMPT="" TEMP=0.7 MAX_TOKENS=128 CTX=4096 EXPECTED=""

parse_args() {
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
}

run_inference() {
  { echo "" | $CLI -m "$MODEL" -p "$PROMPT" \
    --seed "$SEED" --temp "$TEMP" --n-predict "$MAX_TOKENS" --ctx-size "$CTX" \
    -ngl 0 --threads 4 2>/dev/null || true; } | \
    awk '/^assistant$/{f=1; next} f && /^>/{exit} f{print}' | sed '/^$/d'
}

case "${1:-help}" in
  generate)
    shift; parse_args "$@"
    [[ -z "$MODEL" || -z "$PROMPT" ]] && { echo "Need --model and --prompt"; exit 1; }
    run_inference
    ;;
  verify)
    shift; parse_args "$@"
    [[ -z "$MODEL" || -z "$PROMPT" || -z "$EXPECTED" ]] && { echo "Need --model, --prompt, --expected-hash"; exit 1; }
    output=$(run_inference)
    hash=$(printf '%s' "$output" | sha256sum | cut -d' ' -f1)
    if [[ "$hash" == "$EXPECTED" ]]; then
      echo "$output"
      echo ""
      echo "PASS seed=$SEED hash=${hash:0:16}"
    else
      echo "$output"
      echo ""
      echo "FAIL seed=$SEED expected=${EXPECTED:0:16} got=${hash:0:16}"
      exit 1
    fi
    ;;
  hash)
    shift; parse_args "$@"
    [[ -z "$MODEL" || -z "$PROMPT" ]] && { echo "Need --model and --prompt"; exit 1; }
    output=$(run_inference)
    printf '%s' "$output" | sha256sum | cut -d' ' -f1
    ;;
  *)
    cat <<'EOF'
seedgrinder - deterministic LLM seed verification

Commands:
  generate  --model FILE --prompt TEXT [--seed N] [--temp N] [--max-tokens N]
  verify    --model FILE --prompt TEXT --seed N --expected-hash HASH [--temp N]
  hash      --model FILE --prompt TEXT [--seed N] [--temp N]
EOF
    ;;
esac
