# PRD: Deterministic Agent Replay & Verifiable Inference

## Problem

LLM agent conversations are ephemeral and non-reproducible. When an agent makes a mistake, says something interesting, or needs to be audited, there's no way to replay exactly what happened. The industry "solution" is trace recording — saving full request/response logs — which is heavy, lossy, and doesn't enable branching or re-exploration.

Meanwhile, single-GPU local inference is already deterministic. A conversation is fully specified by `(model_hash, messages, seed, temp)` — a tuple that's orders of magnitude smaller than a full trace. Nobody is exploiting this.

## Insight

A seed is an address into output space. With deterministic local inference:
- **Replay**: store the seed per turn, replay the entire conversation from any point
- **Branch**: change the seed at turn N, get an alternate timeline
- **Verify**: anyone with the same model + binary can reproduce the exact output
- **Prove**: a rolling hash chain of seeds + output hashes creates a tamper-evident log
- **Grind**: search seed space for outputs matching criteria (already built)

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│  Hermes Agent (VM)                                       │
│                                                          │
│  run_agent.py                                            │
│    │                                                     │
│    ├── _build_api_kwargs()  ←── inject seed + temp       │
│    ├── _interruptible_api_call()  ←── log to ring buffer │
│    └── response processing  ←── hash output, chain hash  │
│                                                          │
│  Ring Buffer: /tmp/hermes_replay.jsonl (last N turns)    │
└──────────────────┬───────────────────────────────────────┘
                   │ HTTP /v1/chat/completions
                   │ seed, temperature in every request
                   ▼
┌──────────────────────────────────────────────────────────┐
│  llama-server (Host GPU)                                 │
│                                                          │
│  0.0.0.0:11434, single slot, cache_prompt: false         │
│                                                          │
│  Server-side log: /tmp/llama_audit.jsonl                 │
│    {timestamp, seed, prompt_hash, output_hash, tok/s}    │
└──────────────────────────────────────────────────────────┘
```

## Components

### 1. Seed Injection (Hermes Agent — Client Side)

**Where**: `run_agent.py:_build_api_kwargs()` (line 4033)

Add `seed` and `temperature` to every API call. Seed management:

```
Option A: Fixed seed per session (simplest)
  - HERMES_SEED=42 in .env
  - Every turn uses seed=42
  - Entire session is replayable from the start

Option B: Incrementing seed (recommended)
  - Base seed + turn number: seed = base_seed + turn_count
  - Each turn has a unique but predictable seed
  - Can replay from any turn by knowing base_seed + turn_number

Option C: Hash-chained seed (most interesting)
  - seed_0 = base_seed
  - seed_n = hash(seed_{n-1} || output_{n-1}) mod 2^32
  - Each seed depends on the previous output
  - Creates a Merkle-like chain — tamper with any turn and all subsequent seeds change
  - Can verify the entire chain from just the base seed
```

Option C is the most powerful but means you can't skip ahead — you must replay sequentially to verify. Option B is the sweet spot for practical use.

### 2. Ring Buffer (Hermes Agent — Client Side)

**Where**: `run_agent.py:_interruptible_api_call()` (line 3427)

A rolling JSONL buffer of the last N turns (default: 100). Each entry:

```json
{
  "turn": 7,
  "timestamp": "2026-03-27T10:30:00Z",
  "seed": 49,
  "temperature": 0.7,
  "model": "qwen3-coder:30b-a3b",
  "messages_hash": "sha256:abc...",
  "output_hash": "sha256:def...",
  "output_text": "Here's the implementation...",
  "chain_hash": "sha256:ghi...",
  "tool_calls": [{"name": "bash", "args": "ls -la"}],
  "prompt_tokens": 2048,
  "completion_tokens": 256,
  "duration_ms": 1340
}
```

The `chain_hash` is `sha256(previous_chain_hash || output_hash)`. This creates a hash chain — if any turn's output is modified, all subsequent chain_hashes break.

**Ring buffer properties:**
- Fixed size (100 turns = ~500KB typical)
- Oldest entries evicted when full
- Persisted to disk, survives agent restart
- Can be exported as a "proof" file

### 3. Server-Side Audit Log (llama-server — Host Side)

**Where**: llama-server request handler or a lightweight proxy

Independent log on the server side. This is the "second witness" — even if the agent lies about what it received, the server has its own record.

```json
{
  "timestamp": "2026-03-27T10:30:00.123Z",
  "client_ip": "10.141.207.42",
  "seed": 49,
  "temperature": 0.7,
  "prompt_hash": "sha256:abc...",
  "output_hash": "sha256:def...",
  "tokens_generated": 256,
  "generation_ms": 1200
}
```

Note: does NOT store full prompts/outputs (privacy). Only hashes. The full content lives in the client-side ring buffer.

### 4. Replay Engine

A script that takes a ring buffer export and replays it:

```bash
./replay.sh --buffer hermes_replay.jsonl --from-turn 5 --model model.gguf

# Replays turns 5-N, verifying each output hash matches
# If turn 7 was interesting, can branch:
./replay.sh --buffer hermes_replay.jsonl --from-turn 7 --new-seed 999
```

For CPU-based verification (Docker):
```bash
docker run -v ./models:/models seedgrinder replay \
  --buffer hermes_replay.jsonl --model /models/model.gguf
```

### 5. Proof Export

Generate a compact proof file from the ring buffer:

```json
{
  "model_hash": "sha256:abc...",
  "model_name": "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
  "base_seed": 42,
  "temperature": 0.7,
  "turns": [
    {"turn": 0, "seed": 42, "output_hash": "sha256:...", "chain_hash": "sha256:..."},
    {"turn": 1, "seed": 43, "output_hash": "sha256:...", "chain_hash": "sha256:..."},
    ...
  ],
  "final_chain_hash": "sha256:xyz...",
  "exported_at": "2026-03-27T12:00:00Z"
}
```

This is ~200 bytes per turn. A 100-turn conversation proof is ~20KB. Anyone with the model can verify the entire chain by replaying and checking hashes.

## Instrumentation Points

### Hermes Agent (run_agent.py)

| Location | What | Change |
|----------|------|--------|
| Line 4033 `_build_api_kwargs()` | API request construction | Add `seed`, `temperature` params |
| Line 3427 `_interruptible_api_call()` | HTTP execution | Log to ring buffer before/after |
| Line 5760 `run_conversation()` | Main loop | Manage turn counter, seed sequence |
| `config.yaml` | Agent config | Add `replay.enabled`, `replay.base_seed`, `replay.buffer_size` |
| `.env` | Environment | `HERMES_SEED`, `HERMES_TEMPERATURE`, `HERMES_REPLAY=1` |

### llama-server (Host)

| Location | What | Change |
|----------|------|--------|
| Server startup | Launch args | Add `--log-json /tmp/llama_audit.jsonl` or use existing logging |
| Request handler | Per-request | Log seed + prompt_hash + output_hash |
| Alternatively | Proxy approach | Lightweight nginx/mitmproxy that logs without modifying llama-server |

## Configuration

```yaml
# ~/.hermes/config.yaml additions
replay:
  enabled: true
  base_seed: 42
  seed_mode: incrementing  # fixed | incrementing | chained
  temperature: 0.7
  buffer_size: 100         # turns to keep in ring buffer
  buffer_path: /tmp/hermes_replay.jsonl
  log_full_output: true    # false = hash only (saves space)
  export_on_exit: true     # auto-export proof on session end
```

## Verification Modes

### Quick Verify (hash check only)
```bash
# Just check the chain is internally consistent
./verify.sh --proof session_proof.json
# Output: "Chain valid: 47 turns, final hash xyz..."
```

### Full Verify (replay + compare)
```bash
# Replay every turn and verify outputs match
./verify.sh --proof session_proof.json --model model.gguf --full
# Output: "Turn 1: PASS (hash match) ... Turn 47: PASS"
```

### Branch Verify (explore alternatives)
```bash
# What would have happened with a different seed at turn 12?
./verify.sh --proof session_proof.json --model model.gguf \
  --branch-at 12 --new-seed 7777
# Output: original turn 12 output vs. alternate output
```

## Use Cases

1. **Agent debugging**: "Why did the agent hallucinate at turn 23?" → Replay, inspect logits, try different seeds
2. **Conversation branching**: "That response was good but I want to explore alternatives" → Branch from any turn with a new seed
3. **Compliance/audit**: "Prove the agent said X in response to Y" → Export proof, verifier replays
4. **Quality grinding**: "Find a seed where the agent gives the best code review" → Use seed-grinder on the full prompt
5. **Tamper detection**: If anyone modifies the conversation log, the chain hash breaks immediately
6. **Compact archival**: Store 100-turn conversations as 20KB proofs instead of MB of full traces

## Known Limitations

- **CPU != GPU**: Verification must use the same backend (GPU or CPU). The Docker verifier uses CPU — canonical outputs differ from GPU. The proof should record which backend produced it.
- **Context compression**: Hermes compresses context at 85% threshold. Compression creates a new effective prompt — seed replay only works within a compression window. The proof must record compression boundaries.
- **Tool call side effects**: If the agent calls `bash` and gets different output (e.g. `date`), the conversation diverges regardless of seed. The proof should flag non-deterministic tool calls.
- **Model updates**: Different model versions produce different outputs. The model_hash pins the exact GGUF.
- **Streaming**: Streaming responses produce the same tokens but timing differs. Hash the final concatenated output, not individual chunks.

## Implementation Order

1. **Seed injection** — Add seed/temp to `_build_api_kwargs()`. Env var driven. Zero risk.
2. **Ring buffer** — Log turns to JSONL in `_interruptible_api_call()`. Read-only change to agent logic.
3. **Proof export** — Script to extract proof from ring buffer. Standalone.
4. **Replay engine** — Script to replay + verify proofs. Standalone.
5. **Server-side audit** — Add logging to llama-server launch. Independent of agent changes.
6. **Branch mode** — Extend replay to support seed changes mid-conversation.
7. **Docker verifier** — Package CPU binary + replay engine for portable verification.

## Dependencies

- Seedgrinder infrastructure (already built at `~/installing/ollama/seedgrinder/`)
- llama-server with CUDA (already compiled at `~/installing/ollama/llama.cpp/build/bin/`)
- Qwen3-Coder-30B GGUF (already downloaded, verified working)
- Hermes agent source (at `~/installing/hermes-agent/run_agent.py`)

## Success Criteria

- [ ] Replay a 10-turn Hermes conversation from seed alone — all output hashes match
- [ ] Branch at turn 5 with a different seed — get verifiably different output
- [ ] Export a proof, verify it in Docker on a different machine
- [ ] Detect tampered conversation log via broken chain hash
- [ ] Grind seeds on a Hermes system prompt to find optimal agent behavior
