#!/bin/bash
# Embedding-stage experiment: re-run ONLY graphrag's generate_text_embeddings on the
# output of a finished run, on one embedding GPU, once per variant.
#   sbatch --export=ALL,SRC=$PROJ/runs/news609/<run>,VARIANTS="prof:16:512:stock default:16:512:stock d8:16:512:dist8" jobs/embed_test.slurm
# variant = name:embed_text.batch_size:concurrent_requests:mode (stock | distN = EMBED_MODE=dist
# with N worker processes, tools/dist_embed.py). The first variant runs under
# py-spy (stacks of graphrag's process) to see where the client spends its time; repeat it
# unprofiled to get its clean time.
#SBATCH -J embed-test
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env/env.sh
export HF_HUB_OFFLINE=1
SRC=${SRC:?set SRC}
OUT=$PROJ/runs/embedtest/job-$SLURM_JOB_ID; mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES=0 "$VLLM_ENV/bin/vllm" serve "$EMBED_MODEL" --served-model-name embed \
  --host 0.0.0.0 --port 8200 --gpu-memory-utilization 0.30 > "$OUT/vllm-embed.log" 2>&1 &
"$VLLM_ENV/bin/python" tools/lb.py --port 8001 --backends http://localhost:8200 --truncate 8192 \
  > "$OUT/lb-embed.log" 2>&1 &
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu --format=csv,noheader -l 2; done ) \
  > "$OUT/gpu.csv" 2>/dev/null &
# graphrag checks the chat model at start-up; this job has no chat GPU, so answer that check
"$GRAG_ENV/bin/python" - > "$OUT/fake-chat.log" 2>&1 <<'PY' &
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "chat",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
ThreadingHTTPServer(("127.0.0.1", 8300), H).serve_forever()
PY
trap 'kill $(jobs -p) 2>/dev/null' EXIT
until curl -sf localhost:8200/v1/models >/dev/null; do sleep 5; done
first=1
for v in $VARIANTS; do
  IFS=: read -r name bs conc mode <<< "$v"; mode=${mode:-stock}
  R=$OUT/$name; mkdir -p "$R"
  cp -r "$SRC/root/settings.yaml" "$SRC/root/prompts" "$R/" 2>/dev/null || cp "$SRC/root/settings.yaml" "$R/"
  mkdir -p "$R/output"; cp "$SRC"/root/output/*.parquet "$R/output/"
  "$GRAG_ENV/bin/python" - "$R/settings.yaml" "$bs" "$conc" <<'EOF'
import sys, yaml
p, bs, conc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
c = yaml.safe_load(open(p))
c["workflows"] = ["generate_text_embeddings"]
c.setdefault("embed_text", {})["batch_size"] = bs
c["concurrent_requests"] = conc
c["embedding_models"]["default_embedding_model"]["api_base"] = "http://localhost:8001/v1"
for m in c.get("completion_models", {}).values():
    m["api_base"] = "http://localhost:8300/v1"
yaml.safe_dump(c, open(p, "w"), sort_keys=False)
EOF
  T0=$(date +%s)
  if [ $first = 1 ]; then     # profiled run: py-spy starts graphrag as its child (ptrace-safe)
    "$PROJ/pyspy/bin/py-spy" record -r 20 -f raw --nonblocking -o "$OUT/pyspy-$name.txt" -- \
      "$GRAG_ENV/bin/graphrag" index --root "$R" > "$R/index.log" 2> "$OUT/pyspy.log" || echo "variant $name failed"
    first=0
  elif [ "${mode#dist}" != "$mode" ]; then
    EMBED_MODE=dist EMBED_WORKERS=${mode#dist} EMBED_BACKENDS=http://localhost:8200 GRAPHRAG_ROOT="$R" \
      "$GRAG_ENV/bin/python" tools/graphrag_hpc.py index --root "$R" > "$R/index.log" 2>&1 || echo "variant $name failed"
  else
    "$GRAG_ENV/bin/graphrag" index --root "$R" > "$R/index.log" 2>&1 || echo "variant $name failed"
  fi
  grep -q "Pipeline complete" "$R/index.log" && ! grep -q "Pipeline error\|Failed to validate" "$R/index.log" || echo "variant $name FAILED (see $R/index.log)" | tee -a "$OUT/results.txt"
  echo "$name batch_size=$bs concurrent=$conc mode=$mode seconds=$(( $(date +%s) - T0 ))" | tee -a "$OUT/results.txt"
done
