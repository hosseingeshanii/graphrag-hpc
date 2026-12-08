# Source this on Grace or FASTER (login node or inside a job):  source env/env.sh
# Everything big lives on the shared /scratch, so both clusters see the same files.
export PROJ=/scratch/user/$USER/graphrag-hpc
export REPO=${REPO:-$PROJ/code}
export HF_HOME=$PROJ/hf                      # model weights
export PIP_CACHE_DIR=$PROJ/.cache/pip        # keep caches off the 10 GB home quota
export XDG_CACHE_HOME=$PROJ/.cache
export VLLM_ENV=$PROJ/envs/vllm
export GRAG_ENV=$PROJ/envs/graphrag
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export TIKTOKEN_CACHE_DIR=$PROJ/.cache/tiktoken   # compute nodes may lack internet
export LITELLM_LOCAL_MODEL_COST_MAP=True

# Models (ungated, no Hugging Face token needed)
export CHAT_MODEL=${CHAT_MODEL:-Qwen/Qwen2.5-7B-Instruct}
export EMBED_MODEL=${EMBED_MODEL:-BAAI/bge-m3}   # 8k-token input, 1024-dim
export EMBED_DIM=${EMBED_DIM:-1024}

module purge >/dev/null 2>&1
module load Miniforge3/25.3.0-3
