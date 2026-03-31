#!/bin/bash
# Deterministic LLM Inference Benchmark Harness
# Proves bit-exact reproducibility on single 3090, measures performance variance
#
# Usage:
#   ./deterministic-bench.sh -m model.gguf                    # basic: 5 runs, verify determinism
#   ./deterministic-bench.sh --ollama glm-4.7-flash:q4_K_M    # use ollama model directly
#   ./deterministic-bench.sh --ollama qwen3.5:latest -r 10    # 10 runs
#   ./deterministic-bench.sh -m model.gguf --sweep-seeds       # test multiple seeds
#   ./deterministic-bench.sh -m model.gguf --sweep-ctx         # test context size impact

set -euo pipefail

LLAMA_DIR="/home/amiller/installing/ollama/llama.cpp/build/bin"
CLI="$LLAMA_DIR/llama-completion"
BENCH="$LLAMA_DIR/llama-bench"
OUT_DIR="/home/amiller/installing/ollama/benchmarks/deterministic-results"

OLLAMA_MODELS="/media/amiller/fractal-nvme2/ollama-models"

# resolve ollama model name -> GGUF blob path
resolve_ollama_model() {
  local name="$1"
  local repo tag manifest blob_hash blob_path

  # parse "model:tag" or "model" (default: latest)
  if [[ "$name" == */* ]]; then
    # namespace/model:tag (e.g. HammerAI/hermes-4.3:36b-q4_K_M)
    local ns_model="${name%%:*}"
    tag="${name#*:}"; [[ "$tag" == "$name" ]] && tag="latest"
    local ns="${ns_model%%/*}"
    local model="${ns_model#*/}"
    manifest="$OLLAMA_MODELS/manifests/registry.ollama.ai/$ns/$model/$tag"
  else
    tag="${name#*:}"; [[ "$tag" == "$name" ]] && tag="latest"
    local model="${name%%:*}"
    manifest="$OLLAMA_MODELS/manifests/registry.ollama.ai/library/$model/$tag"
  fi

  [[ ! -f "$manifest" ]] && { echo "ERROR: manifest not found: $manifest" >&2; return 1; }

  blob_hash=$(python3 -c "
import json, sys
m = json.load(open('$manifest'))
for l in m['layers']:
    if 'model' in l['mediaType']:
        print(l['digest'].replace(':', '-'))
        break
")
  blob_path="$OLLAMA_MODELS/blobs/$blob_hash"
  [[ ! -f "$blob_path" ]] && { echo "ERROR: blob not found: $blob_path" >&2; return 1; }
  echo "$blob_path"
}

# defaults
MODEL=""
HF_REPO=""
OLLAMA_MODEL=""
RUNS=5
N_GEN=128
N_CTX=4096
SEED=42
N_GPU_LAYERS=99
FLASH_ATTN=1
THREADS=8
TEMP=0
SWEEP_SEEDS=0
SWEEP_CTX=0
PROMPTS=()

DEFAULT_PROMPTS=(
  "Explain the halting problem in one paragraph."
  "Write a Python function that computes the nth Fibonacci number using matrix exponentiation."
  "What are the three laws of thermodynamics? Be concise."
)

usage() {
  echo "Usage: $0 [options]"
  echo "  -m, --model FILE        GGUF model file"
  echo "  --ollama NAME           ollama model (e.g. glm-4.7-flash:q4_K_M)"
  echo "  -hf, --hf-repo REPO     HuggingFace repo (e.g. ggml-org/Qwen3-8B-GGUF)"
  echo "  -r, --runs N            repetitions per prompt (default: 5)"
  echo "  -n, --n-gen N           tokens to generate (default: 128)"
  echo "  -c, --ctx N             context size (default: 4096)"
  echo "  -s, --seed N            RNG seed (default: 42)"
  echo "  -t, --temp N            temperature (default: 0, use >0 for stochastic)"
  echo "  -p, --prompt TEXT       custom prompt (repeatable)"
  echo "  -ngl N                  GPU layers (default: 99)"
  echo "  --sweep-seeds           test seeds 1-5 for reproducibility"
  echo "  --sweep-ctx             test ctx 2048,4096,8192 for output drift"
  echo "  --throughput-only       skip determinism, just benchmark tok/s"
  echo "  --list                  list available ollama models"
  exit 1
}

THROUGHPUT_ONLY=0

while [[ $# -gt 0 ]]; do
  case $1 in
    -m|--model) MODEL="$2"; shift 2;;
    --ollama) OLLAMA_MODEL="$2"; shift 2;;
    -hf|--hf-repo) HF_REPO="$2"; shift 2;;
    -r|--runs) RUNS="$2"; shift 2;;
    -n|--n-gen) N_GEN="$2"; shift 2;;
    -c|--ctx) N_CTX="$2"; shift 2;;
    -s|--seed) SEED="$2"; shift 2;;
    -t|--temp) TEMP="$2"; shift 2;;
    -p|--prompt) PROMPTS+=("$2"); shift 2;;
    -ngl) N_GPU_LAYERS="$2"; shift 2;;
    --sweep-seeds) SWEEP_SEEDS=1; shift;;
    --sweep-ctx) SWEEP_CTX=1; shift;;
    --throughput-only) THROUGHPUT_ONLY=1; shift;;
    --list)
      echo "Available ollama models:"
      find "$OLLAMA_MODELS/manifests" -type f 2>/dev/null | sed "s|$OLLAMA_MODELS/manifests/registry.ollama.ai/||" | \
        awk -F/ '{if($1=="library") print $2":"$3; else print $1"/"$2":"$3}' | sort
      exit 0;;
    -h|--help) usage;;
    *) echo "Unknown: $1"; usage;;
  esac
done

# resolve ollama model to GGUF path
if [[ -n "$OLLAMA_MODEL" ]]; then
  MODEL=$(resolve_ollama_model "$OLLAMA_MODEL")
  echo "Resolved $OLLAMA_MODEL -> $MODEL"
fi

[[ -z "$MODEL" && -z "$HF_REPO" ]] && { echo "Need -m, --ollama, or -hf"; usage; }
[[ ${#PROMPTS[@]} -eq 0 ]] && PROMPTS=("${DEFAULT_PROMPTS[@]}")

mkdir -p "$OUT_DIR"

# resolve model name for output dirs
if [[ -n "$HF_REPO" ]]; then
  MODEL_NAME=$(echo "$HF_REPO" | tr '/' '_')
  HF_FLAGS="-hf $HF_REPO"
  MODEL_FLAGS=""
elif [[ -n "$OLLAMA_MODEL" ]]; then
  MODEL_NAME=$(echo "$OLLAMA_MODEL" | tr '/:' '_')
  HF_FLAGS=""
  MODEL_FLAGS="-m $MODEL"
else
  MODEL_NAME=$(basename "$MODEL" .gguf)
  HF_FLAGS=""
  MODEL_FLAGS="-m $MODEL"
fi

RUN_DIR="$OUT_DIR/${MODEL_NAME}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$RUN_DIR/log.txt"; }

# GPU info
log "=== Deterministic Benchmark ==="
log "Model: ${MODEL:-$HF_REPO}"
log "Runs: $RUNS | Gen: $N_GEN | Ctx: $N_CTX | Seed: $SEED | Temp: $TEMP | GPU layers: $N_GPU_LAYERS"
nvidia-smi --query-gpu=name,memory.total,driver_version,temperature.gpu --format=csv,noheader 2>/dev/null | tee -a "$RUN_DIR/log.txt"
echo "" >> "$RUN_DIR/log.txt"

# common flags for deterministic inference
det_flags() {
  local seed=$1 ctx=$2
  echo "$MODEL_FLAGS $HF_FLAGS \
    --seed $seed --temp $TEMP \
    --ctx-size $ctx --n-predict $N_GEN \
    --n-gpu-layers $N_GPU_LAYERS --flash-attn $FLASH_ATTN \
    --threads $THREADS"
}

# run single inference, capture output + timing
run_inference() {
  local seed=$1 ctx=$2 prompt="$3" outfile="$4"
  local flags=$(det_flags "$seed" "$ctx")
  local start=$(date +%s%N)

  { echo "" | $CLI $flags -p "$prompt" 2>/dev/null || true; } | \
    awk '/^assistant$/{found=1; next} found && /^>/{exit} found{print}' | \
    sed '/^$/d' > "$outfile"

  local end=$(date +%s%N)
  local elapsed_ms=$(( (end - start) / 1000000 ))
  echo "$elapsed_ms"
}

# === THROUGHPUT BENCHMARK (always runs) ===
if [[ -n "$MODEL_FLAGS" ]]; then
  log ""
  log "--- llama-bench throughput ---"
  $BENCH $MODEL_FLAGS -ngl $N_GPU_LAYERS -fa $FLASH_ATTN \
    -p 512 -n 128 -r 3 -o md 2>"$RUN_DIR/bench_stderr.txt" | tee "$RUN_DIR/throughput.md" || {
    log "llama-bench failed (non-fatal), continuing with determinism tests"
    cat "$RUN_DIR/bench_stderr.txt" | tail -5 | tee -a "$RUN_DIR/log.txt"
  }
fi

[[ $THROUGHPUT_ONLY -eq 1 ]] && { log "Done (throughput only)"; exit 0; }

# === DETERMINISM VERIFICATION ===
log ""
log "--- Determinism verification ---"

total_tests=0
pass_tests=0
fail_tests=0

for pi in "${!PROMPTS[@]}"; do
  prompt="${PROMPTS[$pi]}"
  prompt_short="${prompt:0:50}"
  log ""
  log "Prompt $((pi+1)): \"$prompt_short\"..."

  times=()
  for run in $(seq 1 "$RUNS"); do
    outfile="$RUN_DIR/p${pi}_run${run}.txt"
    ms=$(run_inference "$SEED" "$N_CTX" "$prompt" "$outfile")
    times+=("$ms")
    tokens=$(wc -c < "$outfile")
    printf "  Run %d: %dms (%d bytes)\n" "$run" "$ms" "$tokens" | tee -a "$RUN_DIR/log.txt"
  done

  # verify all runs identical
  ref="$RUN_DIR/p${pi}_run1.txt"
  identical=1
  for run in $(seq 2 "$RUNS"); do
    cmp="$RUN_DIR/p${pi}_run${run}.txt"
    if ! diff -q "$ref" "$cmp" >/dev/null 2>&1; then
      identical=0
      log "  MISMATCH: run 1 vs run $run"
      diff "$ref" "$cmp" | head -5 | tee -a "$RUN_DIR/log.txt"
    fi
  done

  total_tests=$((total_tests + 1))
  if [[ $identical -eq 1 ]]; then
    pass_tests=$((pass_tests + 1))
    log "  DETERMINISTIC: all $RUNS runs identical"
  else
    fail_tests=$((fail_tests + 1))
    log "  NON-DETERMINISTIC: outputs differ"
  fi

  # timing stats
  min=${times[0]} max=${times[0]} sum=0
  for t in "${times[@]}"; do
    sum=$((sum + t))
    [[ $t -lt $min ]] && min=$t
    [[ $t -gt $max ]] && max=$t
  done
  avg=$((sum / ${#times[@]}))
  jitter=$((max - min))
  log "  Timing: avg=${avg}ms min=${min}ms max=${max}ms jitter=${jitter}ms"

  # hash the output
  hash=$(sha256sum "$ref" | cut -d' ' -f1)
  log "  Output hash: ${hash:0:16}..."
  echo "$hash" > "$RUN_DIR/p${pi}_hash.txt"
done

# === SEED SWEEP (optional) ===
if [[ $SWEEP_SEEDS -eq 1 ]]; then
  log ""
  log "--- Seed sweep (proving different seeds = different output, same seed = same output) ---"
  prompt="${PROMPTS[0]}"

  for seed in 1 2 3 4 5; do
    for rep in 1 2; do
      outfile="$RUN_DIR/seed${seed}_rep${rep}.txt"
      run_inference "$seed" "$N_CTX" "$prompt" "$outfile" >/dev/null
    done

    total_tests=$((total_tests + 1))
    if diff -q "$RUN_DIR/seed${seed}_rep1.txt" "$RUN_DIR/seed${seed}_rep2.txt" >/dev/null 2>&1; then
      pass_tests=$((pass_tests + 1))
      log "  Seed $seed: rep1 == rep2 (deterministic within seed)"
    else
      fail_tests=$((fail_tests + 1))
      log "  Seed $seed: rep1 != rep2 (NON-DETERMINISTIC)"
    fi
  done

  # verify different seeds produce different output
  unique=$(sha256sum "$RUN_DIR"/seed*_rep1.txt | awk '{print $1}' | sort -u | wc -l)
  log "  Unique outputs across 5 seeds: $unique/5"
fi

# === CONTEXT SIZE SWEEP (optional) ===
if [[ $SWEEP_CTX -eq 1 ]]; then
  log ""
  log "--- Context size sweep (checking if ctx affects output with same prompt) ---"
  prompt="${PROMPTS[0]}"

  for ctx in 2048 4096 8192; do
    outfile="$RUN_DIR/ctx${ctx}.txt"
    run_inference "$SEED" "$ctx" "$prompt" "$outfile" >/dev/null
    hash=$(sha256sum "$outfile" | cut -d' ' -f1)
    log "  ctx=$ctx: ${hash:0:16}..."
  done

  if diff -q "$RUN_DIR/ctx2048.txt" "$RUN_DIR/ctx4096.txt" >/dev/null 2>&1; then
    log "  ctx 2048 vs 4096: IDENTICAL"
  else
    log "  ctx 2048 vs 4096: DIFFER (expected — ctx changes KV cache layout)"
  fi
fi

# === SUMMARY ===
log ""
log "=== SUMMARY ==="
log "Tests: $total_tests | Pass: $pass_tests | Fail: $fail_tests"
log "Results: $RUN_DIR"

# write machine-readable summary
cat > "$RUN_DIR/summary.json" << ENDJSON
{
  "model": "${MODEL:-$HF_REPO}",
  "model_name": "$MODEL_NAME",
  "date": "$(date -Iseconds)",
  "runs_per_prompt": $RUNS,
  "n_gen": $N_GEN,
  "n_ctx": $N_CTX,
  "seed": $SEED,
  "n_gpu_layers": $N_GPU_LAYERS,
  "flash_attn": $FLASH_ATTN,
  "total_tests": $total_tests,
  "pass": $pass_tests,
  "fail": $fail_tests,
  "deterministic": $([ $fail_tests -eq 0 ] && echo true || echo false),
  "gpu": "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
}
ENDJSON

if [[ $fail_tests -eq 0 ]]; then
  log "ALL TESTS PASSED — inference is deterministic"
else
  log "FAILURES DETECTED — see diffs above"
  exit 1
fi
