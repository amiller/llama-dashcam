"""Dashcam benchmark: run an agent task through the deterministic proxy,
verify seeds+hashes are recorded, check if output is reproducible.

Uses llama-server via proxy (port 8084), not Ollama.
"""
import json, time, subprocess, urllib.request, sys, re, hashlib

PROXY = "http://10.141.207.1:8084"
CONTAINER = "dashcam-bench"
IMAGE = "ubuntu:22.04"

TOOLS = [{"type": "function", "function": {
    "name": "run_command",
    "description": "Run a shell command in the Docker container. Returns stdout+stderr.",
    "parameters": {"type": "object", "properties": {
        "command": {"type": "string", "description": "Shell command to execute"}
    }, "required": ["command"]}
}}]

TASK = """You have a fresh Ubuntu 22.04 Docker container. Use run_command to set it up.

Your task: render a 3D Christmas gift box using OSMesa (off-screen OpenGL) and save to /tmp/giftbox.png.

Requirements:
- Red box with gold ribbon cross on top
- Lit with a single white light, dark background
- Use OSMesa for headless rendering (no display needed)
- Output: /tmp/giftbox.png, at least 512x512

Steps:
1. apt-get install -y -qq libosmesa6-dev libglu1-mesa-dev python3-pip 2>/dev/null
2. PYOPENGL_PLATFORM=osmesa pip3 install PyOpenGL numpy Pillow 2>/dev/null
3. Write the render script to /tmp/giftbox.py
4. PYOPENGL_PLATFORM=osmesa python3 /tmp/giftbox.py
5. Verify /tmp/giftbox.png exists and is > 5KB"""


def api_call(messages, seed=None, temperature=0.7):
    body = json.dumps({
        "messages": messages,
        "tools": TOOLS,
        "max_tokens": 4000,
        "temperature": temperature,
        **({"seed": seed} if seed else {}),
    }).encode()
    req = urllib.request.Request(f"{PROXY}/v1/chat/completions", body, {"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
    return resp["choices"][0]["message"], resp.get("timings", {})


def run_in_container(cmd):
    try:
        r = subprocess.run(["docker", "exec", CONTAINER, "bash", "-c", cmd],
                           capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "Command timed out after 120s\nexit_code: 124"
    out = r.stdout[-2000:] if len(r.stdout) > 2000 else r.stdout
    err = r.stderr[-500:] if len(r.stderr) > 500 else r.stderr
    # sanitize non-deterministic noise
    out = re.sub(r'\d+\.\d+s', 'Xs', out)
    out = re.sub(r'\d+:\d+:\d+', 'HH:MM:SS', out)
    out = re.sub(r'\d{2}:\d{2}(?!\d)', 'HH:MM', out)
    out = re.sub(r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d+', r'\1 DD', out)
    out = re.sub(r'\d+\.\d+ [kMG]B', 'X.X MB', out)
    out = re.sub(r'(?m)^(Get|Hit|Fetched|Reading).*\n', '', out)
    return f"stdout: {out}\nstderr: {err}\nexit_code: {r.returncode}"


def run_bench(base_seed=42):
    print(f"Dashcam Bench: gift box render (seed={base_seed})")
    print("=" * 60)

    # reset proxy chain
    urllib.request.urlopen(urllib.request.Request(
        f"{PROXY}/proxy/reset",
        json.dumps({"base_seed": base_seed}).encode(),
        {"Content-Type": "application/json"}))

    # fresh container
    subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", CONTAINER, IMAGE, "sleep", "3600"], capture_output=True)

    messages = [{"role": "user", "content": TASK}]
    t0 = time.time()

    for turn in range(20):
        msg, timings = api_call(messages, temperature=0.7)
        tok_s = timings.get("predicted_per_second", 0)

        if msg.get("tool_calls"):
            for j, tc in enumerate(msg["tool_calls"]):
                tc["id"] = f"call_{turn}_{j}"  # normalize IDs
            messages.append(msg)
            for tc in msg["tool_calls"]:
                args = tc["function"]["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)
                cmd = args.get("command", "")
                short = cmd.split('\n')[0][:70]
                print(f"  T{turn+1}: {short}... ({tok_s:.0f} tok/s)")
                output = run_in_container(cmd)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": output})
        else:
            content = msg.get("content", "") or msg.get("reasoning_content", "")
            print(f"  T{turn+1}: [text] {content[:70]}... ({tok_s:.0f} tok/s)")
            messages.append(msg)
            if turn > 0:
                break
            messages.append({"role": "user", "content": "Use run_command to do this."})

    elapsed = time.time() - t0

    # check result
    r = subprocess.run(
        ["docker", "exec", CONTAINER, "bash", "-c",
         "test -f /tmp/giftbox.png && wc -c < /tmp/giftbox.png"],
        capture_output=True, text=True)
    passed = r.returncode == 0 and int(r.stdout.strip() or 0) > 5000

    # get proof from proxy
    proof = json.loads(urllib.request.urlopen(f"{PROXY}/proxy/export").read())

    # save render
    if passed:
        subprocess.run(["docker", "cp", f"{CONTAINER}:/tmp/giftbox.png",
                        f"/tmp/dashcam_giftbox_seed{base_seed}.png"], capture_output=True)

    print(f"\n{'='*60}")
    print(f"Result: {'PASS' if passed else 'FAIL'}")
    print(f"Turns: {proof['total_turns']}, Time: {elapsed:.0f}s")
    print(f"Chain hash: {proof['final_chain_hash'][:16]}")
    print(f"Proof: {len(proof['turns'])} entries")

    # save proof
    with open(f"/tmp/dashcam_proof_seed{base_seed}.json", "w") as f:
        json.dump(proof, f, indent=2)
    print(f"Proof saved: /tmp/dashcam_proof_seed{base_seed}.json")

    subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
    return proof


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    run_bench(seed)
