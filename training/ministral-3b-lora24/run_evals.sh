#!/bin/bash
# Ministral 3 3B comparison evaluations: identity strict, next-action, memory behavior.
set -euo pipefail
REPO=/workspace/repo
TRAIN=/workspace/venv-train/bin/python
MODEL=/workspace/models/Ministral-3-3B-Instruct-2512-BF16
OUT=/workspace/output/ministral-v2
ADAPTER="$OUT/adapter_best"
[ -f "$ADAPTER/adapter_config.json" ] || ADAPTER="$OUT/adapter_final"
RUN=/workspace/run
export HF_HOME=/workspace/hf
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO

cd "$REPO"
git pull -q

echo "=== identity: base ==="
"$TRAIN" training/ministral-3b-lora24/eval_identity.py --model "$MODEL" --label base \
  --out "$RUN/ministral-identity-base-v2.json"
echo "=== identity: adapter ==="
"$TRAIN" training/ministral-3b-lora24/eval_identity.py --model "$MODEL" --adapter "$ADAPTER" \
  --label adapter --allagash --out "$RUN/ministral-identity-adapter-v2.json"
echo "=== strict identity rescore ==="
"$TRAIN" training/allagash-v2/score_identity_strict.py "$RUN/ministral-identity-adapter-v2.json" \
  --out "$RUN/ministral-identity-adapter-v2-strict.json"
echo "=== next action ==="
"$TRAIN" training/ministral-3b-lora24/eval_next_action.py --model "$MODEL" --adapter "$ADAPTER" \
  --data-dir /workspace/data/mix --out "$RUN/ministral-next-action-v2.json"
echo "=== memory behavior ==="
"$TRAIN" training/allagash-v2/eval_memory.py --backend ministral --model "$MODEL" --adapter "$ADAPTER" \
  --data /workspace/uploads/upload/memory/memory.val.jsonl --out "$RUN/ministral-memory-v2.json"
echo "=== MINISTRAL_EVALS_DONE ==="
