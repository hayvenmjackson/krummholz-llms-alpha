#!/bin/bash
# Allagash v2 evaluations: identity strict, next-action, memory behavior.
set -euo pipefail
REPO=/workspace/repo
TRAIN=/workspace/venv-train/bin/python
MODEL=/workspace/models/MiniCPM5-1B/hf
OUT=/workspace/output/allagash-v2
ADAPTER="$OUT/adapter_best"
[ -f "$ADAPTER/adapter_config.json" ] || ADAPTER="$OUT/adapter_final"
RUN=/workspace/run
export HF_HOME=/workspace/hf
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO

cd "$REPO"
git pull -q

echo "=== identity: base ==="
"$TRAIN" training/allagash-lora24/eval_identity.py --model "$MODEL" --label base \
  --out "$RUN/identity-base-v2.json"
echo "=== identity: adapter ==="
"$TRAIN" training/allagash-lora24/eval_identity.py --model "$MODEL" --adapter "$ADAPTER" \
  --label adapter --allagash --out "$RUN/identity-adapter-v2.json"
echo "=== strict identity rescore ==="
"$TRAIN" training/allagash-v2/score_identity_strict.py "$RUN/identity-adapter-v2.json" \
  --out "$RUN/identity-adapter-v2-strict.json"
echo "=== next action: no-think ==="
"$TRAIN" training/allagash-lora24/eval_next_action.py --model "$MODEL" --adapter "$ADAPTER" \
  --config training/allagash-v2/config.json --data-dir /workspace/data/mix --mode no_think \
  --out "$RUN/next-action-no-think-v2.json"
echo "=== next action: think ==="
"$TRAIN" training/allagash-lora24/eval_next_action.py --model "$MODEL" --adapter "$ADAPTER" \
  --config training/allagash-v2/config.json --data-dir /workspace/data/mix --mode think \
  --out "$RUN/next-action-think-v2.json"
echo "=== memory behavior ==="
"$TRAIN" training/allagash-v2/eval_memory.py --backend minicpm --model "$MODEL" --adapter "$ADAPTER" \
  --data /workspace/uploads/upload/memory/memory.val.jsonl --out "$RUN/memory-v2.json"
echo "=== ALLAGASH_EVALS_DONE ==="
