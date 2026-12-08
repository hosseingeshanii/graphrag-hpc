#!/bin/bash
# Run on a LOGIN node:  bash scripts/download_models.sh
set -euo pipefail
source "$(dirname "$0")/../env/env.sh"
for m in "$CHAT_MODEL" "$EMBED_MODEL"; do
  "$VLLM_ENV/bin/python" -c "from huggingface_hub import snapshot_download as d; print(d('$m', allow_patterns=['*.json','*.safetensors','pytorch_model.bin','*.txt','*.model','tokenizer*']))"
done
# tokenizer files graphrag uses for chunking (fetched once, cached on scratch)
mkdir -p "$TIKTOKEN_CACHE_DIR"
"$GRAG_ENV/bin/python" -c "import tiktoken; [tiktoken.get_encoding(e) for e in ('o200k_base','cl100k_base')]; print('tiktoken cached')"
