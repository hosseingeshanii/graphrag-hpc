"""Download one UltraDomain domain (LightRAG's benchmark, Apache-2.0) and write each
unique document into <root>/input/ for graphrag.

The .jsonl has one row per question, and each row carries its whole source document
in "context", so documents repeat; we keep one copy of each (as LightRAG does).

usage: python scripts/prepare_ultradomain.py --root $PROJ/runs/legal --domain legal
"""
import argparse, json, os, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--domain", default="legal")
a = ap.parse_args()

url = f"https://huggingface.co/datasets/TommyChien/UltraDomain/resolve/main/{a.domain}.jsonl"
cache = os.path.join(os.environ.get("PROJ", "."), "data", f"ultradomain_{a.domain}.jsonl")
os.makedirs(os.path.dirname(cache), exist_ok=True)
if not os.path.exists(cache):
    print("downloading", url)
    urllib.request.urlretrieve(url, cache)

docs = {}                                   # context -> first index, in file order
for line in open(cache):
    docs.setdefault(json.loads(line)["context"], len(docs))

out = os.path.join(a.root, "input")
os.makedirs(out, exist_ok=True)
words = 0
for text, i in docs.items():
    with open(os.path.join(out, f"{a.domain}_{i:04d}.txt"), "w") as f:
        f.write(text)
    words += len(text.split())
print(f"wrote {len(docs)} unique documents (~{words:,} words) to {out}")
