"""Least-outstanding-requests HTTP load balancer for N vLLM servers.

Stock graphrag can only talk to ONE api_base, so for the multi-GPU stock
baseline we put this in front of the vLLM servers. Each new request goes to
the backend with the fewest requests currently in flight, so a GPU that got
long requests automatically receives fewer new ones (dynamic scheduling).

  python tools/lb.py --port 8000 --backends http://n1:8100,http://n1:8101
  GET /lb_stats  -> per-backend in-flight and completed counts
"""
import argparse, asyncio, json, time
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--backends", required=True, help="comma-separated base URLs")
ap.add_argument("--log", default=None, help="CSV: one line per completed request")
ap.add_argument("--truncate", type=int, default=0,
                help="embeddings only: ask vLLM to truncate inputs to this many tokens "
                     "(graphrag splits by its own tokenizer, so a text can still exceed "
                     "the embedding model's limit by a few tokens and abort the run)")
a = ap.parse_args()

backends = [b.rstrip("/") for b in a.backends.split(",")]
inflight = {b: 0 for b in backends}
done = {b: 0 for b in backends}
logf = open(a.log, "w", buffering=1) if a.log else None
if logf:
    logf.write("t_start,t_end,backend,status,req_bytes,resp_bytes\n")
HOP = {"host", "content-length", "transfer-encoding", "connection"}


async def proxy(req: web.Request):
    if req.path == "/lb_stats":
        return web.json_response({"inflight": inflight, "done": done})
    b = min(backends, key=lambda x: inflight[x])          # least outstanding
    inflight[b] += 1
    body = await req.read()
    if a.truncate and req.path.endswith("/embeddings"):
        try:
            j = json.loads(body)
            j.setdefault("truncate_prompt_tokens", a.truncate)
            body = json.dumps(j).encode()
        except ValueError:
            pass
    t0 = time.time()
    try:
        async with req.app["s"].request(
            req.method, b + req.path_qs, data=body,
            headers={k: v for k, v in req.headers.items() if k.lower() not in HOP},
        ) as r:
            data = await r.read()
            status = r.status
            ctype = r.headers.get("content-type", "application/json")
    finally:
        inflight[b] -= 1
        done[b] += 1
    if logf:
        logf.write(f"{t0:.3f},{time.time():.3f},{b},{status},{len(body)},{len(data)}\n")
    return web.Response(body=data, status=status, headers={"content-type": ctype})


async def start(app):
    app["s"] = ClientSession(timeout=ClientTimeout(total=None),
                             connector=TCPConnector(limit=0))


async def stop(app):
    await app["s"].close()


app = web.Application(client_max_size=256 * 1024 * 1024)
app.on_startup.append(start)
app.on_cleanup.append(stop)
app.router.add_route("*", "/{tail:.*}", proxy)
web.run_app(app, host="0.0.0.0", port=a.port, print=None)
