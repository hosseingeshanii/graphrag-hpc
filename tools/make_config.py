"""Create <root>/settings.yaml for stock graphrag, pointed at local vLLM servers.

Starts from graphrag's own `init` template (so it matches the installed version)
and only changes what is needed to talk to vLLM. Everything else stays at graphrag's
defaults, so the baseline is "stock GraphRAG".

usage: python tools/make_config.py --root RUN [--chat-port 8000] [--embed-port 8001]
env:   CONCURRENCY (default 64) = max LLM requests graphrag keeps in flight
"""
import argparse, os, shutil, subprocess, sys, tempfile
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--chat-port", type=int, default=8000)
ap.add_argument("--embed-port", type=int, default=8001)
a = ap.parse_args()

settings = os.path.join(a.root, "settings.yaml")
if not os.path.exists(settings):
    gr = os.path.join(os.path.dirname(sys.executable), "graphrag")
    tmp = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(a.root)))
    subprocess.run([gr, "init", "--root", tmp, "-m", "chat", "-e", "embed"],
                   input="chat\nembed\n", text=True, check=True, capture_output=True)
    os.makedirs(a.root, exist_ok=True)
    shutil.copy(os.path.join(tmp, "settings.yaml"), settings)
    shutil.copytree(os.path.join(tmp, "prompts"), os.path.join(a.root, "prompts"), dirs_exist_ok=True)
    shutil.rmtree(tmp)

cfg = yaml.safe_load(open(settings))
chat = cfg["completion_models"]["default_completion_model"]
chat.update(model_provider="openai", model="chat", api_key="EMPTY",
            api_base=f"http://localhost:{a.chat_port}/v1")
emb = cfg["embedding_models"]["default_embedding_model"]
emb.update(model_provider="openai", model="embed", api_key="EMPTY",
           api_base=f"http://localhost:{a.embed_port}/v1")
# Chunk size (env CHUNK_SIZE; graphrag 3.3 default 1200 tokens, the paper used 600).
if os.environ.get("CHUNK_SIZE"):
    cfg["chunking"]["size"] = int(os.environ["CHUNK_SIZE"])
chunk = cfg["chunking"]["size"]

# Sampling / output caps (env STOCK_SAMPLING=1 restores graphrag's defaults).
# Without a cap, 15-21% of extraction calls loop (repeat records) until the 16k
# context is full; their gleaning turn then overflows the context window.
# Normal extraction output is ~1.6x the chunk, at most ~3.3x, so the cap scales
# with chunk size (EXTRACT_CAP_RATIO, default 3.5). Sampling stays at the
# model's own defaults (Qwen: T=0.7, top_p 0.8, top_k 20, rep. penalty 1.05;
# greedy T=0 looped just as often); a per-request seed keeps runs comparable.
if os.environ.get("STOCK_SAMPLING") != "1":
    args = dict(seed=int(os.environ.get("SEED", 42)),
                max_tokens=int(os.environ.get("MAX_TOKENS", 6144)))
    if os.environ.get("TEMPERATURE"):
        args["temperature"] = float(os.environ["TEMPERATURE"])
    chat["call_args"] = args
    cap = int(os.environ.get("MAX_TOKENS_EXTRACT",
                             round(float(os.environ.get("EXTRACT_CAP_RATIO", 3.5)) * chunk)))
    ext = dict(chat, call_args=dict(args, max_tokens=cap))
    cfg["completion_models"]["extract_completion_model"] = ext
    cfg["extract_graph"]["completion_model_id"] = "extract_completion_model"
cfg["concurrent_requests"] = int(os.environ.get("CONCURRENCY", 64))
cfg.setdefault("vector_store", {})["vector_size"] = int(os.environ.get("EMBED_DIM", 1024))
yaml.safe_dump(cfg, open(settings, "w"), sort_keys=False)
print(f"wrote {settings}: chat :{a.chat_port}, embed :{a.embed_port}, "
      f"concurrency {cfg['concurrent_requests']}, chunk {cfg['chunking']['size']} tokens, "
      f"gleanings {cfg['extract_graph']['max_gleanings']}, "
      f"call_args {chat.get('call_args', 'stock')}, extract cap "
      f"{cfg['completion_models'].get('extract_completion_model', {}).get('call_args', {}).get('max_tokens')}")
