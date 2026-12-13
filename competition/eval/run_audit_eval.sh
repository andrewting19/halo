#!/usr/bin/env bash
# Score the base model or our adapter on the workspace-audit eval, under the settings of every reported number.
#
#   bash competition/eval/run_audit_eval.sh base                  # google/gemma-4-26B-A4B-it
#   bash competition/eval/run_audit_eval.sh tuned                 # the same model with our LoRA adapter
#   bash competition/eval/run_audit_eval.sh tuned fresh_eval_v4
#
# Argument 1: base | tuned. Argument 2: eval split, one of eval_v4 (default), fresh_eval_v4, val_gate_v4,
# val_unseen_gate_v5, val_ood_v6 (files of the dataset andrewting/workspace-audit-eval). Other arguments go to
# competition/eval/eval_audit.py, for example --num_examples 20 for a quick check.
# Environment: SEEDS (default "0 1 2"), OUTPUT_DIR (default outputs/audit-eval), BASE_URL (see below).
#
# Where it runs. The public Halo images keep vLLM and Halo apart, so the reported numbers came from two containers
# on the same network:
#   1. server, Halo vLLM image public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, one GPU with at least 80 GB:
#        bash competition/eval/serve_audit_model.sh tuned        (or base)
#   2. this script, Halo image public.ecr.aws/whitecircle/halo:hopper-1.3.0 (CPU is enough):
#        BASE_URL=http://<server host>:8000/v1 bash competition/eval/run_audit_eval.sh tuned
# Without BASE_URL, this script starts the same server itself; that needs vllm and Halo in one Python environment.
#
# Time on one H200: one seed of eval_v4 took about 20 minutes for the adapter and about 35 minutes for the base
# model, plus about 5 minutes for the vLLM start. Results go to OUTPUT_DIR/<base|tuned>/<split>/summary.json, and
# the mean and standard deviation over seeds are printed.
set -euo pipefail

KIND="${1:-tuned}"
SPLIT="${2:-eval_v4}"
shift $(( $# < 2 ? $# : 2 ))

BASE_MODEL="google/gemma-4-26B-A4B-it"
ADAPTER_REPO="andrewting/gemma-4-26b-a4b-workspace-auditor"
EVAL_REPO="andrewting/workspace-audit-eval"
SEEDS="${SEEDS:-0 1 2}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
# The audit environment lives in this checkout's halo/ package, so it must win over an installed copy.
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
PY="$(command -v python3 || command -v python)"
OUT="${OUTPUT_DIR:-outputs/audit-eval}/$KIND/$SPLIT"

case "$KIND" in
  base | tuned) ;;
  *) echo "first argument must be base or tuned, got: $KIND" >&2; exit 2 ;;
esac

DATA="$("$PY" -c "from huggingface_hub import hf_hub_download as d; print(d('$EVAL_REPO', '$SPLIT.jsonl', repo_type='dataset'))")"

if [ -n "${BASE_URL:-}" ]; then
  SERVER_ARGS=(--base_url "$BASE_URL" --model audit-model)
  # The client waits for the server, because a 26B model takes minutes to load.
  "$PY" - "$BASE_URL" <<'EOF'
import sys, time, urllib.request
url = sys.argv[1].rstrip("/") + "/models"
for _ in range(240):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            if r.status == 200 and b"audit-model" in r.read():
                sys.exit(0)
    except OSError:
        pass
    time.sleep(5)
sys.exit(f"no server with the model audit-model at {url} after 20 minutes")
EOF
else
  SERVER_ARGS=(
    --serve "$BASE_MODEL" --model audit-model
    --chat_template jinja-templates/gemma4/gemma4-reasoning-effort.jinja
    --vllm_arg=--gpu-memory-utilization=0.85 --vllm_arg=--enable-prefix-caching
    --vllm_arg=--moe-backend=triton --vllm_arg=--max-model-len=49152
  )
  if [ "$KIND" = tuned ]; then
    SERVER_ARGS+=(--adapter "$("$PY" -c "from huggingface_hub import snapshot_download as s; print(s('$ADAPTER_REPO'))")")
  fi
fi

# Settings of every reported number: temperature 1.0, top_p 1.0, no top_k, min_p 0.05, reasoning effort medium,
# the reasoning of earlier turns kept in the prompt, at most 16 turns and 12 tool calls per turn, graded under the
# reward contract of the GRPO config.
"$PY" competition/eval/eval_audit.py \
  --dataset "$DATA" \
  "${SERVER_ARGS[@]}" \
  --training_config competition/configs/gemma4-26b-a4b-audit-env-grpo-control-lora.yaml \
  --temperature 1.0 \
  --top_p 1.0 \
  --top_k -1 \
  --min_p 0.05 \
  --max_turns 16 \
  --reasoning_effort medium \
  --carry_all_reasoning \
  --save_reasoning \
  --sandbox_backend local \
  --env_kwargs '{"max_tool_calls_per_turn": 12}' \
  --max_workers 32 \
  --seeds $SEEDS \
  --output_dir "$OUT" \
  "$@"
