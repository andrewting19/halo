#!/usr/bin/env bash
# Start the vLLM server that competition/eval/run_audit_eval.sh scores, with the flags of every reported number.
# Run it on the public Halo vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0), one GPU with at least
# 80 GB (measured on one H200):
#
#   bash competition/eval/serve_audit_model.sh base     # google/gemma-4-26B-A4B-it
#   bash competition/eval/serve_audit_model.sh tuned    # the same model with our LoRA adapter
#
# Both serve the model under the name audit-model on port 8000 (PORT overrides it).
set -euo pipefail

KIND="${1:-tuned}"
BASE_MODEL="google/gemma-4-26B-A4B-it"
ADAPTER_REPO="andrewting/gemma-4-26b-a4b-workspace-auditor"
PORT="${PORT:-8000}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$(command -v python3 || command -v python)"

case "$KIND" in
  base) MODEL_ARGS=(--served-model-name audit-model) ;;
  tuned)
    ADAPTER_DIR="$("$PY" -c "from huggingface_hub import snapshot_download as s; print(s('$ADAPTER_REPO'))")"
    MODEL_ARGS=(--enable-lora --max-lora-rank 64 --lora-modules "audit-model=$ADAPTER_DIR")
    ;;
  *) echo "first argument must be base or tuned, got: $KIND" >&2; exit 2 ;;
esac

exec vllm serve "$BASE_MODEL" \
  --port "$PORT" \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --chat-template "$REPO_ROOT/jinja-templates/gemma4/gemma4-reasoning-effort.jinja" \
  --return-tokens-as-token-ids \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --moe-backend triton \
  --max-model-len 49152 \
  --seed 0 \
  "${MODEL_ARGS[@]}"
