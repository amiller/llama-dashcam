#!/bin/bash
# GPU seed grinder — find interesting LLM outputs by brute-forcing seeds
# Uses llama-server to keep model loaded, hits HTTP API per seed
#
# Usage:
#   ./seed-grinder.sh --model model.gguf --prompt "Write a haiku about chaos" \
#     --temp 0.8 --seeds 1-1000 --scorer keywords --scorer-args "entropy,order,decay"
set -euo pipefail

LLAMA_DIR="${LLAMA_DIR:-/home/amiller/installing/ollama/llama.cpp/build/bin}"
SERVER="$LLAMA_DIR/llama-server"
CLI="$LLAMA_DIR/llama-completion"
PORT=8899
OUT_DIR="/home/amiller/installing/ollama/seedgrinder/results"

MODEL="" PROMPT="" TEMP=0.8 MAX_TOKENS=128 CTX=4096 NGL=99
SEED_START=1 SEED_END=100 TOP_N=10
SCORER="length" SCORER_ARGS=""
CANONICALIZE=0
SERVER_PID=""

usage() {
  cat <<'EOF'
Usage: seed-grinder.sh [options]
  --model, -m FILE       GGUF model
  --prompt, -p TEXT       generation prompt
  --temp, -t N           temperature (default: 0.8)
  --max-tokens, -n N     max tokens (default: 128)
  --ctx, -c N            context size (default: 4096)
  --seeds RANGE          seed range, e.g. 1-1000 (default: 1-100)
  --top N                keep top N results (default: 10)
  --scorer TYPE          keywords|length|regex (default: length)
  --scorer-args ARGS     scorer arguments (comma-separated keywords, regex pattern, etc.)
  --canonicalize         re-run top results on CPU for canonical hashes
  --ngl N                GPU layers (default: 99)
  --port N               server port (default: 8899)
EOF
  exit 1
}

while [[ $# -gt 0 ]]; do
  case $1 in
    --model|-m) MODEL="$2"; shift 2;;
    --prompt|-p) PROMPT="$2"; shift 2;;
    --temp|-t) TEMP="$2"; shift 2;;
    --max-tokens|-n) MAX_TOKENS="$2"; shift 2;;
    --ctx|-c) CTX="$2"; shift 2;;
    --seeds) IFS=- read SEED_START SEED_END <<< "$2"; shift 2;;
    --top) TOP_N="$2"; shift 2;;
    --scorer) SCORER="$2"; shift 2;;
    --scorer-args) SCORER_ARGS="$2"; shift 2;;
    --canonicalize) CANONICALIZE=1; shift;;
    --ngl) NGL="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    -h|--help) usage;;
    *) echo "Unknown: $1"; usage;;
  esac
done

[[ -z "$MODEL" || -z "$PROMPT" ]] && { echo "Need --model and --prompt"; usage; }

RUN_ID=$(date +%Y%m%d_%H%M%S)
RUN_DIR="$OUT_DIR/$RUN_ID"
mkdir -p "$RUN_DIR"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$RUN_DIR/grind.log"; }

cleanup() {
  [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null && wait "$SERVER_PID" 2>/dev/null
  log "Server stopped"
}
trap cleanup EXIT

# --- Scorers ---
score_output() {
  local text="$1"
  case "$SCORER" in
    keywords)
      local count=0
      IFS=',' read -ra words <<< "$SCORER_ARGS"
      for w in "${words[@]}"; do
        grep -qi "$w" <<< "$text" && count=$((count + 1))
      done
      echo "$count"
      ;;
    length)
      local len=${#text}
      # prefer outputs in 50-500 char range, penalize very short/long
      if [[ $len -lt 10 ]]; then echo 0
      elif [[ $len -lt 50 ]]; then echo 1
      elif [[ $len -le 500 ]]; then echo 3
      elif [[ $len -le 1000 ]]; then echo 2
      else echo 1; fi
      ;;
    regex)
      grep -cP "$SCORER_ARGS" <<< "$text" 2>/dev/null || echo 0
      ;;
    *)
      echo 1
      ;;
  esac
}

# --- Start server ---
log "=== Seed Grinder ==="
log "Model: $MODEL"
log "Prompt: ${PROMPT:0:60}..."
log "Temp: $TEMP | Seeds: $SEED_START-$SEED_END | Scorer: $SCORER($SCORER_ARGS)"
log "Starting llama-server on port $PORT..."

$SERVER -m "$MODEL" --port "$PORT" -ngl "$NGL" -c "$CTX" -np 1 \
  --no-slots 2>"$RUN_DIR/server.log" &
SERVER_PID=$!

# wait for server ready
for i in $(seq 1 30); do
  curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1 && break
  sleep 1
done
curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1 || { log "Server failed to start"; exit 1; }
log "Server ready (pid=$SERVER_PID)"

# --- Grind ---
total=$((SEED_END - SEED_START + 1))
log "Grinding $total seeds..."

prompt_json=$(python3 -c "import json,sys; print(json.dumps(sys.argv[1]))" "$PROMPT")

# write all results as JSONL, sort later
ALL_JSONL="$RUN_DIR/all.jsonl"
> "$ALL_JSONL"

done_count=0
for seed in $(seq "$SEED_START" "$SEED_END"); do
  response=$(curl -sf "http://localhost:$PORT/completion" \
    -H "Content-Type: application/json" \
    -d "{
      \"prompt\": $prompt_json,
      \"seed\": $seed,
      \"temperature\": $TEMP,
      \"n_predict\": $MAX_TOKENS,
      \"cache_prompt\": false,
      \"stream\": false
    }" 2>/dev/null) || continue

  # extract text and score in one python call, write JSONL
  python3 -c "
import json, sys, re
resp = json.loads(sys.argv[1])
text = resp.get('content', '')
if not text: sys.exit()
seed = $seed
scorer = '$SCORER'
scorer_args = '$SCORER_ARGS'
# score
if scorer == 'keywords':
    words = [w.strip() for w in scorer_args.split(',')]
    score = sum(1 for w in words if w.lower() in text.lower())
elif scorer == 'regex':
    score = len(re.findall(scorer_args, text))
else:  # length
    l = len(text)
    score = 0 if l < 10 else 1 if l < 50 else 3 if l <= 500 else 2 if l <= 1000 else 1
import hashlib
h = hashlib.sha256(text.encode()).hexdigest()
print(json.dumps({'seed': seed, 'score': score, 'output': text, 'gpu_hash': h}))
" "$response" >> "$ALL_JSONL" 2>/dev/null

  done_count=$((done_count + 1))
  if (( done_count % 50 == 0 )); then
    best=$(python3 -c "
import json
best=0
for line in open('$ALL_JSONL'):
    s=json.loads(line).get('score',0)
    if s>best: best=s
print(best)
" 2>/dev/null)
    log "  $done_count/$total seeds (best score: $best)"
  fi
done

log "Grinding complete: $done_count seeds processed"

# --- Sort and display results ---
log ""
log "=== Top $TOP_N Results ==="

python3 << PYEOF
import json

entries = [json.loads(line) for line in open('$ALL_JSONL')]
entries.sort(key=lambda x: x['score'], reverse=True)
top = entries[:$TOP_N]

result = {
    "model": "$MODEL",
    "prompt": $prompt_json,
    "temp": $TEMP,
    "max_tokens": $MAX_TOKENS,
    "scorer": "$SCORER",
    "scorer_args": "$SCORER_ARGS",
    "seed_range": [$SEED_START, $SEED_END],
    "entries": top
}
with open('$RUN_DIR/results.json', 'w') as f:
    json.dump(result, f, indent=2)

for i, e in enumerate(top):
    print(f"  #{i+1} seed={e['seed']} score={e['score']} hash={e['gpu_hash'][:16]}")
    preview = e['output'][:80].replace('\n', ' ')
    print(f"      {preview}...")
    print()
PYEOF

# --- Canonicalize on CPU ---
if [[ $CANONICALIZE -eq 1 ]]; then
  log ""
  log "=== Canonicalizing top results on CPU ==="

  canonical_seeds=$(python3 -c "
import json
with open('$RUN_DIR/results.json') as f:
    data = json.load(f)
for e in data['entries'][:$TOP_N]:
    print(e['seed'])
  ")

  for seed in $canonical_seeds; do
    [[ "$seed" == "0" ]] && continue
    log "  CPU run: seed=$seed"

    cpu_output=$({ echo "" | $CLI -m "$MODEL" -p "$PROMPT" \
      --seed "$seed" --temp "$TEMP" --n-predict "$MAX_TOKENS" --ctx-size "$CTX" \
      -ngl 0 --threads 4 2>/dev/null || true; } | \
      awk '/^assistant$/{f=1; next} f && /^>/{exit} f{print}' | sed '/^$/d')

    cpu_hash=$(printf '%s' "$cpu_output" | sha256sum | cut -d' ' -f1)
    log "    hash=${cpu_hash:0:16}"

    # save canonical output
    printf '%s' "$cpu_output" > "$RUN_DIR/canonical_seed${seed}.txt"
    echo "$cpu_hash" > "$RUN_DIR/canonical_seed${seed}.hash"
  done

  # update results.json with canonical hashes
  python3 << PYEOF2
import json, os
with open('$RUN_DIR/results.json') as f:
    data = json.load(f)
for e in data['entries']:
    hashfile = f'$RUN_DIR/canonical_seed{e["seed"]}.hash'
    txtfile = f'$RUN_DIR/canonical_seed{e["seed"]}.txt'
    if os.path.exists(hashfile):
        e['cpu_hash'] = open(hashfile).read().strip()
        e['cpu_output'] = open(txtfile).read()
with open('$RUN_DIR/results.json', 'w') as f:
    json.dump(data, f, indent=2)
PYEOF2

  log "Canonical hashes saved"
fi

log ""
log "Results: $RUN_DIR/results.json"
