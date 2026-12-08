#!/bin/bash
# Start vLLM servers on THIS node (called via srun from stock_ngpu.slurm).
#   node_servers.sh OUTDIR gpu:port:role [gpu:port:role ...]   role = chat|embed
set -u
source env/env.sh
export HF_HUB_OFFLINE=1 PATH=$VLLM_ENV/bin:$PATH
OUT=$1; shift
for s in "$@"; do
  IFS=: read -r gpu port role <<< "$s"
  log="$OUT/vllm-$role-$(hostname -s)-gpu$gpu.log"
  if [ "$role" = chat ]; then
    CUDA_VISIBLE_DEVICES=$gpu vllm serve "$CHAT_MODEL" --served-model-name chat \
      --host 0.0.0.0 --port "$port" --max-model-len 16384 \
      --gpu-memory-utilization 0.90 --enable-prefix-caching > "$log" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES=$gpu vllm serve "$EMBED_MODEL" --served-model-name embed \
      --host 0.0.0.0 --port "$port" --gpu-memory-utilization 0.30 > "$log" 2>&1 &
  fi
done
( while true; do nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \
    --format=csv,noheader -l 2; done ) > "$OUT/gpu-$(hostname -s).csv" 2>/dev/null &
trap 'kill $(jobs -p) 2>/dev/null' EXIT TERM
wait
