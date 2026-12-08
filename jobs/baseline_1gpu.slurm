#!/bin/bash
# Week-1 baseline: stock Microsoft graphrag, LLM served by vLLM on ONE A100.
#   sbatch --export=ALL,RUN_NAME=news100,LIMIT=100 jobs/baseline_1gpu.slurm
# GPU 0: chat model (extraction, summaries, reports)  <- the GPU we measure
# GPU 1: embedding model (bge-m3; kept separate so it doesn't disturb GPU 0)
#SBATCH -J grag-base
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:2
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export REPO=$PWD
source env/env.sh
export HF_HUB_OFFLINE=1          # models are already on scratch
export CONCURRENCY=${CONCURRENCY:-64}

RUN_NAME=${RUN_NAME:-news100}
LIMIT=${LIMIT:-100}
RUN=$PROJ/runs/$RUN_NAME
OUT=$RUN/job-$SLURM_JOB_ID
mkdir -p "$OUT"
echo "run=$RUN job=$SLURM_JOB_ID node=$(hostname)"; nvidia-smi -L

# 1. data + graphrag config (idempotent)
[ -d "$RUN/input" ] || { echo "no input: run scripts/prepare_data.py on a login node first"; exit 1; }
"$GRAG_ENV/bin/python" tools/make_config.py --root "$RUN"

# 2. vLLM servers
export PATH=$VLLM_ENV/bin:$PATH   # ninja etc. for any kernel vLLM still builds
CUDA_VISIBLE_DEVICES=0 "$VLLM_ENV/bin/vllm" serve "$CHAT_MODEL" --served-model-name chat \
  --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.90 --enable-prefix-caching \
  > "$OUT/vllm-chat.log" 2>&1 &
CHAT_PID=$!
CUDA_VISIBLE_DEVICES=1 "$VLLM_ENV/bin/vllm" serve "$EMBED_MODEL" --served-model-name embed \
  --port 8001 --gpu-memory-utilization 0.30 \
  > "$OUT/vllm-embed.log" 2>&1 &
EMB_PID=$!
trap 'kill $CHAT_PID $EMB_PID $SMI_PID 2>/dev/null || true' EXIT
SMI_PID=""
for port in 8000 8001; do
  for i in $(seq 1 120); do curl -sf localhost:$port/health >/dev/null && break; sleep 5; done
  curl -sf localhost:$port/health >/dev/null || { echo "vLLM on $port failed"; tail -50 "$OUT"/vllm-*.log; exit 1; }
done
echo "vLLM up"

# 3. GPU utilization sampling every 2 s
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 2 > "$OUT/gpu.csv" &
SMI_PID=$!

# 4. index, timed
rm -rf "$RUN/output" "$RUN/cache"     # fresh run, no LLM cache reuse
T0=$(date +%s)
"$GRAG_ENV/bin/graphrag" index --root "$RUN" 2>&1 | tee "$OUT/index.log"
T1=$(date +%s)
echo "TOTAL_INDEX_SECONDS=$((T1-T0))" | tee "$OUT/total.txt"

# 5. keep results
curl -s localhost:8000/metrics > "$OUT/vllm-chat-metrics.txt" || true
cp -r "$RUN/output" "$OUT/output"
"$GRAG_ENV/bin/python" tools/stage_times.py "$OUT" | tee "$OUT/stage_times.txt"
