#!/bin/bash
# Stock-graphrag scaling: the SAME unmodified graphrag, but its LLM requests are
# spread over NGPU vLLM servers (one model copy per GPU) by tools/lb.py.
#   NGPU chat GPUs + 1 embedding GPU  ->  nodes = ceil((NGPU+1)/2)
#   sbatch -N 2 --export=ALL,NGPU=2,RUN_NAME=news100 jobs/stock_ngpu.slurm
#   sbatch -N 3 --export=ALL,NGPU=4,RUN_NAME=news100 jobs/stock_ngpu.slurm
# graphrag keeps CONCURRENCY = 64*NGPU requests in flight (64 per GPU, as in
# the 1-GPU baseline), so each GPU sees the same load as before.
#SBATCH -J grag-stock
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export REPO=$PWD
source env/env.sh
export HF_HUB_OFFLINE=1
export PATH=$VLLM_ENV/bin:$PATH
NGPU=${NGPU:?set NGPU}
export CONCURRENCY=${CONCURRENCY:-$((64 * NGPU))}
RUN_NAME=${RUN_NAME:-news100}
RUN=$PROJ/runs/$RUN_NAME
OUT=$RUN/stock-g$NGPU${TAG:+-$TAG}-job-$SLURM_JOB_ID
mkdir -p "$OUT"
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
NEED=$(( (NGPU + 2) / 2 ))
(( ${#NODES[@]} >= NEED )) || { echo "need $NEED nodes for NGPU=$NGPU"; exit 1; }
echo "run=$RUN job=$SLURM_JOB_ID ngpu=$NGPU nodes=${NODES[*]} concurrency=$CONCURRENCY"

[ -d "$RUN/input" ] || { echo "no input"; exit 1; }
# private graphrag root per job (input shared read-only) so jobs can run concurrently
ROOT=$OUT/root; mkdir -p "$ROOT"; ln -sfn "$RUN/input" "$ROOT/input"
"$GRAG_ENV/bin/python" tools/make_config.py --root "$ROOT"

# --- layout: GPU slot k -> node k/2, device k%2. Slots 0..NGPU-1 chat, slot NGPU embed.
declare -A SPEC   # node -> "gpu:port:role ..."
CHAT_URLS=()
for k in $(seq 0 "$NGPU"); do
  node=${NODES[$((k / 2))]}; gpu=$((k % 2))
  if (( k < NGPU )); then role=chat; port=$((8100 + k)); CHAT_URLS+=("http://$node:$port")
  else role=embed; port=8200; EMBED_URL="http://$node:$port"; fi
  SPEC[$node]="${SPEC[$node]:-} $gpu:$port:$role"
done

PIDS=()
for node in "${!SPEC[@]}"; do
  echo "$node:${SPEC[$node]}"
  srun -N1 -n1 -w "$node" --overlap --gres=gpu:a100:2 \
    bash jobs/node_servers.sh "$OUT" ${SPEC[$node]} &
  PIDS+=($!)
done
trap 'kill ${PIDS[*]} ${LB_PIDS:-} 2>/dev/null || true' EXIT

for url in "${CHAT_URLS[@]}" "$EMBED_URL"; do
  for i in $(seq 1 360); do curl -sf "$url/health" >/dev/null && break; sleep 5; done
  curl -sf "$url/health" >/dev/null || { echo "server $url failed"; tail -n 40 "$OUT"/vllm-*.log; exit 1; }
done
echo "all vLLM servers up"

# --- graphrag talks to localhost:8000 (chat, balanced) and :8001 (embed)
IFS=,; CHAT_LIST="${CHAT_URLS[*]}"; unset IFS
"$VLLM_ENV/bin/python" tools/lb.py --port 8000 --backends "$CHAT_LIST" --log "$OUT/lb-chat.csv" > "$OUT/lb-chat.log" 2>&1 &
LB_PIDS="$!"
"$VLLM_ENV/bin/python" tools/lb.py --port 8001 --backends "$EMBED_URL" --truncate 8192 > "$OUT/lb-embed.log" 2>&1 &
LB_PIDS="$LB_PIDS $!"
for p in 8000 8001; do
  for i in $(seq 1 30); do curl -sf localhost:$p/health >/dev/null && break; sleep 1; done
done

# REPORT_SCHEDULE / EXTRACT_MODE unset -> unmodified graphrag CLI, else tools/graphrag_hpc.py
#   REPORT_SCHEDULE=level|flat|flat-lpt   EXTRACT_MODE=stock|dist (per-GPU pulling workers)
export EMBED_BACKENDS="$EMBED_URL" CHAT_BACKENDS="$CHAT_LIST" GRAPHRAG_ROOT="$ROOT" PER_GPU=$((CONCURRENCY / NGPU))
[ "${KEEP_CACHE:-0}" = 1 ] && export EXTRACT_RAW="$OUT/extract_raw.jsonl"
if [ -n "${REPORT_SCHEDULE:-}${EXTRACT_MODE:-}${CONTEXT_PROCS:-}${SUMMARIZE_MODE:-}${EMBED_MODE:-}" ]; then
  RUNNER=("$GRAG_ENV/bin/python" tools/graphrag_hpc.py)
else
  RUNNER=("$GRAG_ENV/bin/graphrag")
fi
echo "runner: ${RUNNER[*]} REPORT_SCHEDULE=${REPORT_SCHEDULE:-stock} EXTRACT_MODE=${EXTRACT_MODE:-stock} CONTEXT_PROCS=${CONTEXT_PROCS:-0} SUMMARIZE_MODE=${SUMMARIZE_MODE:-stock} EMBED_MODE=${EMBED_MODE:-stock}"

# CPU use of the graphrag process (all threads), every 5 s: is the client the bottleneck?
cpu_sampler() {
  local pid="" hz; hz=$(getconf CLK_TCK)
  for i in $(seq 1 60); do pid=$(pgrep -n -f "index --root $ROOT" || true); [ -n "$pid" ] && break; sleep 1; done
  [ -n "$pid" ] || return 0
  echo "t,cores,rss_mb" > "$OUT/graphrag_cpu.csv"
  local prev now t0; prev=$(awk '{print $14+$15}' /proc/$pid/stat); t0=$(date +%s)
  while kill -0 "$pid" 2>/dev/null; do
    sleep 5
    now=$(awk '{print $14+$15}' /proc/$pid/stat 2>/dev/null) || break
    rss=$(awk '/VmRSS/{print int($2/1024)}' /proc/$pid/status 2>/dev/null || echo 0)
    echo "$(( $(date +%s) - t0 )),$(awk -v a=$prev -v b=$now -v h=$hz 'BEGIN{printf "%.2f",(b-a)/h/5}'),$rss" >> "$OUT/graphrag_cpu.csv"
    prev=$now
  done
}
cpu_sampler & CPU_PID=$!

T0=$(date +%s)
"${RUNNER[@]}" index --root "$ROOT" 2>&1 | while IFS= read -r l; do printf '%s %s\n' "$(date +%T)" "$l"; done | tee "$OUT/index.log"
T1=$(date +%s)
echo "TOTAL_INDEX_SECONDS=$((T1-T0))" | tee "$OUT/total.txt"
kill $CPU_PID 2>/dev/null || true

curl -s localhost:8000/lb_stats > "$OUT/lb_stats.json" || true
ln -sfn root/output "$OUT/output"
# KEEP_CACHE=1 keeps graphrag's LLM cache (raw extraction outputs) for offline analysis
[ "${KEEP_CACHE:-0}" = 1 ] || rm -rf "$ROOT/cache"
"$GRAG_ENV/bin/python" tools/stage_times.py "$OUT" | tee "$OUT/stage_times.txt"
"$GRAG_ENV/bin/python" tools/vllm_timeline.py "$OUT"/vllm-chat-*.log > "$OUT/vllm_timeline.csv"
