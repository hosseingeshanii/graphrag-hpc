#!/bin/bash
# One-time setup, run on a LOGIN node (needs internet):  bash env/setup_env.sh
# Creates two separate conda envs so vLLM's and graphrag's pinned deps don't fight.
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$PROJ/envs" "$HF_HOME" "$PIP_CACHE_DIR"

if [ ! -x "$VLLM_ENV/bin/python" ]; then
  conda create -y -p "$VLLM_ENV" python=3.11
fi
"$VLLM_ENV/bin/pip" install --upgrade pip
"$VLLM_ENV/bin/pip" install vllm "huggingface_hub[cli]"
# prebuilt FlashInfer kernels: compute nodes have no nvcc, so vLLM cannot JIT-compile them
"$VLLM_ENV/bin/vllm" download-kernels

if [ ! -x "$GRAG_ENV/bin/python" ]; then
  conda create -y -p "$GRAG_ENV" python=3.11
fi
"$GRAG_ENV/bin/pip" install --upgrade pip
"$GRAG_ENV/bin/pip" install graphrag pyyaml pandas pyarrow requests

mkdir -p "$PROJ/locks"
"$VLLM_ENV/bin/pip" freeze > "$PROJ/locks/vllm-freeze.txt"
"$GRAG_ENV/bin/pip" freeze > "$PROJ/locks/graphrag-freeze.txt"
echo "vllm:     $("$VLLM_ENV/bin/python" -c 'import vllm; print(vllm.__version__)')"
echo "graphrag: $("$GRAG_ENV/bin/pip" show graphrag | awk '/^Version/{print $2}')"
