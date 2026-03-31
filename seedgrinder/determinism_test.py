"""Determinism test: run the OSMesa agent bench twice with the same seed, verify identical outputs.

Uses the llama-proxy (port 8084) which injects seeds and tracks hash chains.
Compares two runs: same base_seed → every turn should produce identical content hashes.
"""
import json, time, subprocess, urllib.request, sys

PROXY = "http://10.141.207.1:8084"
DISTRO = "ubuntu"
IMAGE = "ubuntu:22.04"
SETUP = "apt-get update -qq 2>/dev/null && apt-get install -y -qq python3-pip 2>/dev/null && echo READY"
HINT = "Package manager: apt-get. Install: libosmesa6-dev libglu1-mesa-dev python3-pip"

TOOLS = [{"type": "function", "function": {
    "name": "run_command",
    "description": "Run a shell command in the Docker container. Returns stdout and stderr.",
    "parameters": {"type": "object", "properties": {
        "command": {"type": "string", "description": "The shell command to execute"}
    }, "required": ["command"]}
}}]

TASK = """You have a fresh Ubuntu 22.04 Docker container. Use run_command to set it up.

Your task: render a 3D beachball using OSMesa (off-screen OpenGL) and save to /tmp/beachball.png.

DETERMINISM RULES (follow exactly):
- Use a snapshot-based Debian repository to avoid mirror/timing variance:
  echo 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20240101T000000Z/ bookworm main' > /etc/apt/sources.list
  But since this is Ubuntu, instead use: apt-get update 2>/dev/null | tail -1
  and redirect ALL apt/pip output to /dev/null to avoid timestamp noise in output.
- Pin pip packages: pip install PyOpenGL==3.1.7 numpy==1.24.4 Pillow==10.2.0
- Do NOT use date, time, or any command that produces non-deterministic output.
- Suppress all progress bars and timestamps: use -qq, --quiet, 2>/dev/null.
- The ONLY stdout should be from your script's print() calls.

SETUP:
- apt-get install -y -qq libosmesa6-dev libglu1-mesa-dev python3-pip 2>/dev/null
- PYOPENGL_PLATFORM=osmesa must be set before importing OpenGL
- Keep it simple: colored sphere slices with lighting.
- Write the script to /tmp/beachball.py, run it, verify /tmp/beachball.png exists."""


def api_call(messages, temperature=0.7):
    body = json.dumps({
        "messages": messages,
        "tools": TOOLS,
        "max_tokens": 2000,
        "temperature": temperature,
        # no seed — proxy injects it
    }).encode()
    req = urllib.request.Request(
        f"{PROXY}/v1/chat/completions", body,
        {"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
    return resp["choices"][0]["message"]


def run_in_container(container, cmd):
    try:
        r = subprocess.run(
            ["docker", "exec", container, "bash", "-c", cmd],
            capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "Command timed out after 120s\nexit_code: 124"
    out = r.stdout[-2000:] if len(r.stdout) > 2000 else r.stdout
    err = r.stderr[-1000:] if len(r.stderr) > 1000 else r.stderr
    # strip non-deterministic noise from output
    import re
    # remove timing lines, progress percentages, download speeds
    out = re.sub(r'\d+\.\d+s', 'Xs', out)  # timing
    out = re.sub(r'\d+:\d+:\d+', 'HH:MM:SS', out)  # HH:MM:SS timestamps
    out = re.sub(r'\d{2}:\d{2}(?!\d)', 'HH:MM', out)  # HH:MM timestamps (ls -l)
    out = re.sub(r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d+', r'\1 DD', out)  # month day
    out = re.sub(r'\d+\.\d+ [kMG]B', 'X.X MB', out)  # download sizes vary
    out = re.sub(r'(?m)^(Get|Hit|Fetched|Reading).*\n', '', out)  # apt progress
    return f"stdout: {out}\nstderr: {err}\nexit_code: {r.returncode}"


def run_agent(run_id, base_seed):
    container = f"det-test-{run_id}"
    print(f"\n{'='*60}")
    print(f"Run {run_id} | base_seed={base_seed}")
    print(f"{'='*60}")

    # reset proxy chain
    urllib.request.urlopen(urllib.request.Request(
        f"{PROXY}/proxy/reset",
        json.dumps({"base_seed": base_seed}).encode(),
        {"Content-Type": "application/json"}))

    # fresh container
    subprocess.run(["docker", "rm", "-f", container], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", container, IMAGE, "sleep", "3600"], capture_output=True)
    subprocess.run(["docker", "exec", container, "bash", "-c", SETUP], capture_output=True, timeout=300)

    messages = [{"role": "user", "content": TASK}]

    for turn in range(15):
        msg = api_call(messages, temperature=0.7)

        if msg.get("tool_calls"):
            # normalize tool call IDs for determinism
            for j, tc in enumerate(msg["tool_calls"]):
                tc["id"] = f"call_{turn}_{j}"
            messages.append(msg)
            for tc in msg["tool_calls"]:
                args = tc["function"]["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)
                cmd = args.get("command", "")
                short = cmd.split('\n')[0][:70]
                print(f"  T{turn+1}: {short}...")

                output = run_in_container(container, cmd)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": output})  # ID already normalized
        else:
            content = msg.get("content", "")
            print(f"  T{turn+1}: [text] {content[:70]}...")
            messages.append(msg)
            if turn > 0:
                break
            messages.append({"role": "user", "content": "Use run_command to do this."})

    # check result
    r = subprocess.run(
        ["docker", "exec", container, "bash", "-c", "test -f /tmp/beachball.png && wc -c < /tmp/beachball.png"],
        capture_output=True, text=True)
    passed = r.returncode == 0 and int(r.stdout.strip() or 0) > 5000

    # get proof
    proof = json.loads(urllib.request.urlopen(f"{PROXY}/proxy/export").read())

    # save render
    if passed:
        subprocess.run(["docker", "cp", f"{container}:/tmp/beachball.png",
                        f"/tmp/det_test_{run_id}.png"], capture_output=True)

    subprocess.run(["docker", "rm", "-f", container], capture_output=True)

    print(f"  => {'PASS' if passed else 'FAIL'} | {proof['total_turns']} turns | chain: {proof['final_chain_hash'][:16]}")
    return proof


# --- Main ---
base_seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42

proof_a = run_agent("A", base_seed)
proof_b = run_agent("B", base_seed)

print(f"\n{'='*60}")
print("DETERMINISM COMPARISON")
print(f"{'='*60}")

turns_a = proof_a["turns"]
turns_b = proof_b["turns"]
max_turns = max(len(turns_a), len(turns_b))
matches = 0
mismatches = 0

for i in range(max_turns):
    a = turns_a[i] if i < len(turns_a) else None
    b = turns_b[i] if i < len(turns_b) else None
    if a and b:
        match = a["content_hash"] == b["content_hash"]
        seed_match = a["seed"] == b["seed"]
        if match:
            matches += 1
            print(f"  turn {a['turn']:2d}: MATCH  seed={a['seed']} content={a['content_hash']} chain={a['chain_hash'][:12]}")
        else:
            mismatches += 1
            print(f"  turn {a['turn']:2d}: DIFFER seed={a['seed']}vs{b['seed']} A={a['content_hash']} B={b['content_hash']}")
    else:
        mismatches += 1
        print(f"  turn {i+1:2d}: MISSING in {'B' if a else 'A'}")

print(f"\n  {matches} matches, {mismatches} mismatches out of {max_turns} turns")
if mismatches == 0:
    print("  FULLY DETERMINISTIC")
elif mismatches == 1 and max_turns > 5:
    divergence = next(i for i in range(max_turns) if i < len(turns_a) and i < len(turns_b) and turns_a[i]["content_hash"] != turns_b[i]["content_hash"])
    print(f"  DIVERGED at turn {divergence+1} — likely non-deterministic tool output (apt, pip timing)")
else:
    print(f"  NON-DETERMINISTIC — {mismatches} turns differ")

# save proofs
for label, proof in [("A", proof_a), ("B", proof_b)]:
    with open(f"/tmp/det_proof_{label}.json", "w") as f:
        json.dump(proof, f, indent=2)
    print(f"  Proof {label}: /tmp/det_proof_{label}.json")
