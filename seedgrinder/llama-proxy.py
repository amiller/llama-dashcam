"""Transparent proxy for llama.cpp with deterministic replay support.

Sits between clients and llama-server. For every chat completion:
- Injects seed if missing (base_seed + turn_count, Option B from PRD)
- Logs request/response with cache coherence, hashes, timing
- Maintains hash chain: chain_hash = sha256(prev_chain || output_hash)
- Serves dashboard and proof export
"""
import asyncio, json, time, hashlib
from collections import deque
from pathlib import Path
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, StreamingResponse, JSONResponse, Response
from starlette.routing import Route
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
import httpx, uvicorn

UPSTREAM = "http://10.141.207.1:8081"
RING = deque(maxlen=500)
LOG_FILE = Path("/tmp/llama_proxy_log.jsonl")
TRANSCRIPT = Path("/tmp/llama_proxy_transcript.jsonl")  # full I/O for replay

# determinism state
BASE_SEED = 42
turn_count = 0
chain_hash = hashlib.sha256(b"genesis").hexdigest()

def sha256(s):
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()

def short_hash(s):
    return sha256(s)[:12]

def next_seed():
    global turn_count
    turn_count += 1
    return (BASE_SEED + turn_count) % (2**32)

async def dashboard(request):
    return HTMLResponse(DASHBOARD_HTML)

async def ring_endpoint(request):
    return JSONResponse(list(RING))

async def export_proof(request):
    """Export compact proof: seed + hashes per turn, verifiable offline."""
    proof = {
        "model": "qwen3-coder:30b",
        "base_seed": BASE_SEED,
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "turns": [
            {
                "turn": e.get("turn"),
                "seed": e.get("seed"),
                "temperature": e.get("temperature"),
                "prompt_hash": e.get("prompt_hash"),
                "content_hash": e.get("content_hash"),
                "chain_hash": e.get("chain_hash"),
                "coherence": e.get("coherence"),
                "tok_s": e.get("tok_s"),
            }
            for e in RING if e.get("content_hash")
        ],
        "final_chain_hash": chain_hash,
        "total_turns": turn_count,
    }
    return JSONResponse(proof)

async def reset_chain(request):
    """Reset determinism state for a new session."""
    global turn_count, chain_hash
    body = await request.json() if request.method == "POST" else {}
    turn_count = 0
    chain_hash = sha256("genesis")
    global BASE_SEED
    BASE_SEED = body.get("base_seed", 42)
    RING.clear()
    # archive previous transcript, start fresh
    if TRANSCRIPT.exists() and TRANSCRIPT.stat().st_size > 0:
        ts = time.strftime("%Y%m%d_%H%M%S")
        TRANSCRIPT.rename(Path(f"/tmp/llama_transcript_{ts}.jsonl"))
    TRANSCRIPT.write_text("")
    return JSONResponse({"ok": True, "base_seed": BASE_SEED})

async def proxy(request):
    global chain_hash
    path = request.path_params.get("path", request.url.path.lstrip("/"))
    url = f"{UPSTREAM}/{path}"
    qs = str(request.query_params)
    if qs:
        url += f"?{qs}"

    headers = dict(request.headers)
    headers.pop("host", None)
    headers.pop("content-length", None)
    body = await request.body()

    t0 = time.time()
    is_chat = path.endswith("chat/completions") and request.method == "POST"
    req_data = {}
    injected_seed = None

    if is_chat and body:
        req_data = json.loads(body)
        # seed injection: if no seed provided, inject deterministic one
        if "seed" not in req_data:
            injected_seed = next_seed()
            req_data["seed"] = injected_seed
        body = json.dumps(req_data).encode()

    is_stream = req_data.get("stream", False) if is_chat else False

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=5.0)) as client:
        if is_stream:
            collected_content = []
            async def stream_gen():
                global chain_hash
                timings = {}
                async with client.stream(request.method, url, content=body, headers=headers) as r:
                    async for line in r.aiter_lines():
                        yield line + "\n"
                        if line.startswith("data: ") and line != "data: [DONE]":
                            try:
                                chunk = json.loads(line[6:])
                                if "timings" in chunk:
                                    timings.update(chunk["timings"])
                                delta = chunk.get("choices", [{}])[0].get("delta", {})
                                tok = delta.get("content", "")
                                if tok:
                                    collected_content.append(tok)
                            except json.JSONDecodeError:
                                pass
                    yield "\n"
                content = "".join(collected_content)
                elapsed = time.time() - t0
                entry = build_entry(req_data, timings, elapsed, content=content, stream=True, injected_seed=injected_seed)
                content_h = entry["content_hash"]
                if content_h:
                    chain_hash = sha256(chain_hash + content_h)
                entry["chain_hash"] = chain_hash
                log_entry(entry, messages=req_data.get("messages"),
                          full_response={"role": "assistant", "content": content})

            return StreamingResponse(stream_gen(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        else:
            resp = await client.request(request.method, url, content=body, headers=headers)
            elapsed = time.time() - t0

            if is_chat:
                try:
                    data = resp.json()
                    timings = data.get("timings", {})
                    msg = data.get("choices", [{}])[0].get("message", {})
                    resp_body = resp.content
                    content = msg.get("content", "")
                    entry = build_entry(req_data, timings, elapsed, content=content, injected_seed=injected_seed)
                    content_h = entry["content_hash"]
                    if content_h:
                        chain_hash = sha256(chain_hash + content_h)
                    entry["chain_hash"] = chain_hash
                    log_entry(entry, messages=req_data.get("messages"), full_response=msg)
                except Exception:
                    resp_body = resp.content
            else:
                resp_body = resp.content

            return Response(
                content=resp_body,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type")
            )

def build_entry(req_data, timings, elapsed, content="", stream=False, injected_seed=None):
    cache_n = timings.get("cache_n", 0)
    prompt_n = timings.get("prompt_n", 0)
    predicted_n = timings.get("predicted_n", 0)
    total_prompt = cache_n + prompt_n
    coherence = cache_n / total_prompt if total_prompt else 0

    msgs = req_data.get("messages", [])
    last_msg = msgs[-1].get("content", "")[:100] if msgs else ""
    prompt_hash = short_hash(json.dumps(msgs)) if msgs else ""

    return {
        "turn": turn_count,
        "ts": time.strftime("%H:%M:%S"),
        "epoch": time.time(),
        "elapsed": round(elapsed, 2),
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "predicted_n": predicted_n,
        "coherence": round(coherence, 3),
        "tok_s": round(timings.get("predicted_per_second", 0), 1),
        "prompt_tok_s": round(timings.get("prompt_per_second", 0), 1),
        "seed": req_data.get("seed"),
        "seed_injected": injected_seed is not None,
        "temperature": req_data.get("temperature"),
        "max_tokens": req_data.get("max_tokens"),
        "n_messages": len(msgs),
        "last_msg": last_msg,
        "prompt_hash": prompt_hash,
        "content_hash": short_hash(content) if content else "",
        "chain_hash": "",  # filled by caller
        "stream": stream,
        "has_tools": bool(req_data.get("tools")),
    }

def log_entry(entry, messages=None, full_response=None):
    RING.append(entry)
    with LOG_FILE.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    # full transcript for replay — messages + response
    if messages is not None or full_response is not None:
        transcript_entry = {
            "turn": entry.get("turn"),
            "seed": entry.get("seed"),
            "temperature": entry.get("temperature"),
            "messages": messages,
            "response": full_response,
            "chain_hash": entry.get("chain_hash"),
        }
        with TRANSCRIPT.open("a") as f:
            f.write(json.dumps(transcript_entry) + "\n")

DASHBOARD_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>llama proxy</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0d1117;color:#e6edf3;font:13px/1.5 'JetBrains Mono',Consolas,monospace;padding:12px}
h1{font-size:15px;color:#58a6ff;margin-bottom:4px}
.sub{font-size:11px;color:#8b949e;margin-bottom:10px}
.stats{display:flex;gap:12px;margin-bottom:12px;flex-wrap:wrap}
.stat{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:8px 14px}
.stat .val{font-size:22px;font-weight:bold}
.stat .lbl{font-size:11px;color:#8b949e}
table{width:100%;border-collapse:collapse}
th{text-align:left;padding:4px 6px;border-bottom:1px solid #30363d;color:#8b949e;font-size:11px;position:sticky;top:0;background:#0d1117}
td{padding:4px 6px;border-bottom:1px solid #21262d;white-space:nowrap}
.hi{color:#3fb950}.lo{color:#f85149}.mid{color:#d29922}
.msg{max-width:200px;overflow:hidden;text-overflow:ellipsis;color:#8b949e}
.hash{font-size:10px;color:#8b949e;font-family:monospace}
.seed-inj{color:#bc8cff}
.btns{margin-bottom:10px;display:flex;gap:8px}
.btn{background:#21262d;border:1px solid #30363d;color:#e6edf3;padding:4px 12px;border-radius:4px;cursor:pointer;font-size:12px}
.btn:hover{background:#30363d}
</style></head><body>
<h1>llama.cpp proxy — deterministic replay</h1>
<div class="sub" id="chainInfo">chain: --</div>
<div class="btns">
  <button class="btn" onclick="resetChain()">Reset Chain</button>
  <button class="btn" onclick="exportProof()">Export Proof</button>
</div>
<div class="stats" id="stats"></div>
<table><thead><tr>
<th>#</th><th>time</th><th>seed</th><th>coh</th><th>cache</th><th>prompt</th><th>gen</th><th>tok/s</th><th>elapsed</th><th>chain</th><th>content</th><th>msgs</th><th>last message</th>
</tr></thead><tbody id="tb"></tbody></table>
<script>
async function poll(){
  const r=await fetch('/proxy/ring')
  const data=await r.json()
  const tb=document.getElementById('tb')
  const st=document.getElementById('stats')
  if(!data.length)return
  const avgCoh=data.reduce((a,d)=>a+d.coherence,0)/data.length
  const avgToks=data.filter(d=>d.tok_s>0).reduce((a,d)=>a+d.tok_s,0)/(data.filter(d=>d.tok_s>0).length||1)
  const totalGen=data.reduce((a,d)=>a+d.predicted_n,0)
  const injected=data.filter(d=>d.seed_injected).length
  const last=data[data.length-1]
  document.getElementById('chainInfo').textContent=`chain: ${last.chain_hash||'--'} | base_seed: ${data[0].seed||'--'} | turns: ${data.length}`
  st.innerHTML=`
    <div class="stat"><div class="val">${data.length}</div><div class="lbl">requests</div></div>
    <div class="stat"><div class="val ${avgCoh>.5?'hi':avgCoh>.2?'mid':'lo'}">${(avgCoh*100).toFixed(0)}%</div><div class="lbl">avg coherence</div></div>
    <div class="stat"><div class="val">${avgToks.toFixed(0)}</div><div class="lbl">avg tok/s</div></div>
    <div class="stat"><div class="val">${totalGen.toLocaleString()}</div><div class="lbl">total gen</div></div>
    <div class="stat"><div class="val ${injected>0?'seed-inj':''}">${injected}</div><div class="lbl">seeds injected</div></div>
  `
  tb.innerHTML=data.slice().reverse().map(d=>{
    const cc=d.coherence>.5?'hi':d.coherence>.2?'mid':'lo'
    const sc=d.seed_injected?'seed-inj':''
    return `<tr>
      <td>${d.turn}</td><td>${d.ts}</td>
      <td class="${sc}">${d.seed||''}</td>
      <td class="${cc}">${(d.coherence*100).toFixed(0)}%</td>
      <td>${d.cache_n}</td><td>${d.prompt_n}</td><td>${d.predicted_n}</td>
      <td>${d.tok_s}</td><td>${d.elapsed}s</td>
      <td class="hash">${(d.chain_hash||'').slice(0,8)}</td>
      <td class="hash">${d.content_hash||''}</td>
      <td>${d.n_messages}</td>
      <td class="msg">${d.last_msg||''}</td>
    </tr>`
  }).join('')
}
async function resetChain(){
  const seed=prompt('Base seed (default 42):','42')
  if(seed===null)return
  await fetch('/proxy/reset',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({base_seed:parseInt(seed)})})
  poll()
}
async function exportProof(){
  const r=await fetch('/proxy/export')
  const proof=await r.json()
  const blob=new Blob([JSON.stringify(proof,null,2)],{type:'application/json'})
  const a=document.createElement('a');a.href=URL.createObjectURL(blob)
  a.download=`proof_${proof.base_seed}_${proof.total_turns}turns.json`;a.click()
}
poll()
setInterval(poll,2000)
</script></body></html>"""

app = Starlette(
    routes=[
        Route("/proxy/dashboard", dashboard),
        Route("/proxy/ring", ring_endpoint),
        Route("/proxy/export", export_proof),
        Route("/proxy/reset", reset_chain, methods=["POST"]),
        Route("/{path:path}", proxy, methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"]),
    ],
    middleware=[Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])],
)

if __name__ == "__main__":
    uvicorn.run(app, host="10.141.207.1", port=8084, log_level="warning")
