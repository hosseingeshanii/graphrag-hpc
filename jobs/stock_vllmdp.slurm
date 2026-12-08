#!/bin/bash
# Baseline with NO code of ours in the request path: unmodified graphrag talks to ONE
# vLLM endpoint, and vLLM's own data-parallel serving spreads requests over NGPU
# engine copies (2 per node). Same GPUs, model and settings as stock_ngpu.slurm.
#   NGPU chat GPUs + 1 embedding GPU  ->  nodes = ceil((NGPU+1)/2)
#   sbatch -N 5 -A <acct> --export=ALL,NGPU=8,RUN_NAME=news609 jobs/stock_vllmdp.slurm
#SBATCH -J grag-vllmdp
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export REPO=$PWD
source env/env.sh
export HF_HUB_OFFLINE=1
export PATH=$VLLM_ENV/bin:$PATH
NGPU=${NGPU:?set NGPU}
(( NGPU % 2 == 0 )) || { echo "NGPU must be even (2 engines per node)"; exit 1; }
export CONCURRENCY=${CONCURRENCY:-$((64 * NGPU))}
RUN_NAME=${RUN_NAME:-news100}
RUN=$PROJ/runs/$RUN_NAME
OUT=$RUN/vllmdp-g$NGPU${TAG:+-$TAG}-job-$SLURM_JOB_ID
mkdir -p "$OUT"
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
NCHAT=$((NGPU / 2))
(( ${#NODES[@]} >= NCHAT + 1 )) || { echo "need $((NCHAT + 1)) nodes"; exit 1; }
HEAD=${NODES[0]}; EMBED_NODE=${NODES[$NCHAT]}
echo "run=$RUN job=$SLURM_JOB_ID ngpu=$NGPU head=$HEAD nodes=${NODES[*]} concurrency=$CONCURRENCY"

[ -d "$RUN/input" ] || { echo "no input"; exit 1; }
ROOT=$OUT/root; mkdir -p "$ROOT"; ln -sfn "$RUN/input" "$ROOT/input"
"$GRAG_ENV/bin/python" tools/make_config.py --root "$ROOT"

COMMON=(--served-model-name chat --max-model-len 16384 --gpu-memory-utilization 0.90
        --enable-prefix-caching --data-parallel-size "$NGPU" --data-parallel-size-local 2
        --data-parallel-address "$HEAD" --data-parallel-rpc-port 13345)
PIDS=()
for r in $(seq 0 $((NCHAT - 1))); do
  node=${NODES[$r]}; log="$OUT/vllm-chat-$node.log"
  if (( r == 0 )); then
    extra=(--host 0.0.0.0 --port 8000)                         # API server + ranks 0,1
  else
    extra=(--headless --data-parallel-start-rank $((2 * r)))    # engines only
  fi
  srun -N1 -n1 -w "$node" --overlap --gres=gpu:a100:2 bash -c '
    source env/env.sh; export HF_HUB_OFFLINE=1 PATH=$VLLM_ENV/bin:$PATH
    ( while true; do nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \
        --format=csv,noheader -l 2; done ) > "'"$OUT"'/gpu-$(hostname -s).csv" 2>/dev/null &
    exec vllm serve "$CHAT_MODEL" "$@"' _ "${COMMON[@]}" "${extra[@]}" > "$log" 2>&1 &
  PIDS+=($!)
done
srun -N1 -n1 -w "$EMBED_NODE" --overlap --gres=gpu:a100:2 \
  bash jobs/node_servers.sh "$OUT" 0:8200:embed &
PIDS+=($!)
trap 'kill ${PIDS[*]} ${LB_PIDS:-} 2>/dev/null || true' EXIT

for url in "http://$HEAD:8000" "http://$EMBED_NODE:8200"; do
  for i in $(seq 1 360); do curl -sf "$url/health" >/dev/null && break; sleep 5; done
  curl -sf "$url/health" >/dev/null || { echo "server $url failed"; tail -n 40 "$OUT"/vllm-*.log; exit 1; }
done
# health on the API server can pass before every remote engine is up; require a real reply
for i in $(seq 1 120); do
  curl -sf "http://$HEAD:8000/v1/completions" -H 'Content-Type: application/json' \
    -d '{"model":"chat","prompt":"hi","max_tokens":1}' >/dev/null && break; sleep 5
done
echo "vLLM data-parallel endpoint and embedding server up"

# graphrag's config points at localhost:8000 (chat) and :8001 (embed). The batch step runs
# on $HEAD, so :8000 IS vLLM's own API server: no balancer of ours on the chat path.
[ "$(hostname -s)" = "$HEAD" ] || { echo "batch host $(hostname -s) != head $HEAD"; exit 1; }
"$VLLM_ENV/bin/python" tools/lb.py --port 8001 --backends "http://$EMBED_NODE:8200" > "$OUT/lb-embed.log" 2>&1 &
LB_PIDS="$!"
for i in $(seq 1 30); do curl -sf localhost:8001/health >/dev/null && break; sleep 1; done

export GRAPHRAG_ROOT="$ROOT"
T0=$(date +%s)
"$GRAG_ENV/bin/graphrag" index --root "$ROOT" 2>&1 | while IFS= read -r l; do printf '%s %s\n' "$(date +%T)" "$l"; done | tee "$OUT/index.log"
T1=$(date +%s)
echo "TOTAL_INDEX_SECONDS=$((T1-T0))" | tee "$OUT/total.txt"

ln -sfn root/output "$OUT/output"
rm -rf "$ROOT/cache"
"$GRAG_ENV/bin/python" tools/stage_times.py "$OUT" | tee "$OUT/stage_times.txt"
"$GRAG_ENV/bin/python" tools/vllm_timeline.py "$OUT"/vllm-chat-*.log > "$OUT/vllm_timeline.csv" || true
