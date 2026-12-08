"""Check that EMBED_MODE=dist writes the same vector store as stock graphrag.

Runs graphrag's generate_text_embeddings twice on a copy of a finished run's output,
against a fake embedding server whose vector is a deterministic function of the text
(so any difference in which text gets which vector, or in row order, shows up):
  A = stock graphrag   B = graphrag_hpc.py with EMBED_MODE=dist
then compares every lancedb table: same ids, same order, same vectors.

usage: python tools/check_embed.py RUN_OUT_DIR WORKDIR   (CPU only; ~minutes on news100)
"""
import hashlib, json, os, shutil, subprocess, sys, threading, time
import numpy as np
import yaml

src, work = sys.argv[1], sys.argv[2]
PORT, DIM = 18211, 1024
here = os.path.dirname(os.path.abspath(__file__))


def serve():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "chat/completions" in self.path:     # graphrag's start-up check of the chat model
                out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "chat",
                                  "choices": [{"index": 0, "finish_reason": "stop",
                                               "message": {"role": "assistant", "content": "ok"}}],
                                  "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            inp = body["input"] if isinstance(body["input"], list) else [body["input"]]
            data = []
            for i, t in enumerate(inp):
                seed = int.from_bytes(hashlib.sha256(str(t).encode()).digest()[:8], "little")
                v = np.random.default_rng(seed).standard_normal(DIM)
                data.append({"object": "embedding", "index": i, "embedding": (v / np.linalg.norm(v)).tolist()})
            out = json.dumps({"object": "list", "data": data, "model": "embed",
                              "usage": {"prompt_tokens": 0, "total_tokens": 0}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()


threading.Thread(target=serve, daemon=True).start()
time.sleep(1)
roots = {}
for name in ("A", "B"):
    r = os.path.join(work, name)
    shutil.rmtree(r, ignore_errors=True)
    os.makedirs(os.path.join(r, "output"))
    shutil.copy(os.path.join(src, "root", "settings.yaml"), r)
    if os.path.isdir(os.path.join(src, "root", "prompts")):
        shutil.copytree(os.path.join(src, "root", "prompts"), os.path.join(r, "prompts"))
    for f in os.listdir(os.path.join(src, "root", "output")):
        if f.endswith(".parquet"):
            shutil.copy(os.path.join(src, "root", "output", f), os.path.join(r, "output"))
    c = yaml.safe_load(open(os.path.join(r, "settings.yaml")))
    c["workflows"] = ["generate_text_embeddings"]
    c["embedding_models"]["default_embedding_model"]["api_base"] = f"http://127.0.0.1:{PORT}/v1"
    for m in c.get("completion_models", {}).values():
        m["api_base"] = f"http://127.0.0.1:{PORT}/v1"
    yaml.safe_dump(c, open(os.path.join(r, "settings.yaml"), "w"), sort_keys=False)
    roots[name] = r

py = sys.executable
env = dict(os.environ)
t = time.time()
subprocess.run([os.path.join(os.path.dirname(py), "graphrag"), "index", "--root", roots["A"]],
               check=True, env=env, stdout=open(os.path.join(work, "A.log"), "w"), stderr=subprocess.STDOUT)
ta = time.time() - t
env.update(EMBED_MODE="dist", EMBED_BACKENDS=f"http://127.0.0.1:{PORT}", EMBED_WORKERS="4",
           EMBED_TRUNCATE="0", GRAPHRAG_ROOT=roots["B"])
t = time.time()
subprocess.run([py, os.path.join(here, "graphrag_hpc.py"), "index", "--root", roots["B"]],
               check=True, env=env, stdout=open(os.path.join(work, "B.log"), "w"), stderr=subprocess.STDOUT)
tb = time.time() - t

import lancedb
ok = True
dbA, dbB = lancedb.connect(os.path.join(roots["A"], "output", "lancedb")), lancedb.connect(os.path.join(roots["B"], "output", "lancedb"))
names = sorted(dbA.table_names())
for n in names:
    a, b = dbA.open_table(n).to_pandas(), dbB.open_table(n).to_pandas()
    same_ids = a["id"].tolist() == b["id"].tolist()
    va, vb = np.stack(a["vector"].to_numpy()), np.stack(b["vector"].to_numpy())
    same_vec = va.shape == vb.shape and bool(np.array_equal(va, vb))
    print(f"{n}: rows {len(a)} vs {len(b)}, same ids+order {same_ids}, identical vectors {same_vec}")
    ok &= same_ids and same_vec and len(a) == len(b) > 0
print(f"tables {names} vs {sorted(dbB.table_names())}")
print(f"ALL IDENTICAL={ok}; stock {ta:.0f} s, dist {tb:.0f} s (fake server, CPU only)")
