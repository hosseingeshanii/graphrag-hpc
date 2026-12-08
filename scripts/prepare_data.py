"""Download the MultiHop-RAG news corpus (the 'News' dataset in Edge et al.)
and write one .txt per article into <root>/input/ for graphrag.

usage: python scripts/prepare_data.py --root $PROJ/runs/news --limit 100
"""
import argparse, json, os, re, urllib.request

URL = "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/corpus.json"

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--limit", type=int, default=0, help="first N articles (0 = all, ~609)")
ap.add_argument("--cache", default=os.path.join(os.environ.get("PROJ", "."), "data", "multihop_corpus.json"))
a = ap.parse_args()

os.makedirs(os.path.dirname(a.cache), exist_ok=True)
if not os.path.exists(a.cache):
    print("downloading", URL)
    urllib.request.urlretrieve(URL, a.cache)
docs = json.load(open(a.cache))
if a.limit:
    docs = docs[: a.limit]

out = os.path.join(a.root, "input")
os.makedirs(out, exist_ok=True)
ntok = 0
for i, d in enumerate(docs):
    body = d.get("body", "")
    text = f"{d.get('title','')}\n{d.get('published_at','')}\n\n{body}"
    slug = re.sub(r"[^A-Za-z0-9]+", "_", d.get("title", "doc"))[:60]
    with open(os.path.join(out, f"{i:05d}_{slug}.txt"), "w") as f:
        f.write(text)
    ntok += len(body.split())
print(f"wrote {len(docs)} articles (~{int(ntok*1.3):,} tokens) to {out}")
