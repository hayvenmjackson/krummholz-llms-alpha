#!/bin/bash
# Allagash v2 repair run on the temporary RTX 4090 pod.
# Expects identity data generated into /workspace/data/identity and adapter_best at /workspace/models/adapter_best.
set -euo pipefail

REPO=/workspace/repo
TRAIN=/workspace/venv-train/bin/python
OUT=/workspace/output/allagash-v2
DATA=/workspace/data/mix
export HF_HOME=/workspace/hf
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO
export GIT_COMMIT="$(git -C "$REPO" rev-parse HEAD)"

mkdir -p "$OUT" "$DATA" /workspace/run
exec > >(tee -a /workspace/run/allagash-v2.log) 2>&1
echo "=== $(date -u +%FT%TZ) start Allagash v2 ==="
cd "$REPO"
git pull -q

echo "=== build mixed data ==="
"$TRAIN" training/allagash-v2/prepare_mixed_data.py \
  --cu /workspace/uploads/upload/cu --identity /workspace/data/identity \
  --memory /workspace/uploads/upload/memory --out "$DATA"

echo "=== validate and lock ==="
"$TRAIN" training/minicpm5-1b-lora24/validate_data.py \
  --config training/allagash-v2/config.json \
  --data-dir "$DATA" \
  --report "$OUT/data-validation.json" \
  --write-lock "$DATA/data.lock.json"
cp "$DATA/data.lock.json" "$OUT/data.lock.json"

echo "=== dry run ==="
"$TRAIN" training/minicpm5-1b-lora24/train_sft.py --config training/allagash-v2/config.json --dry-run

echo "=== train Allagash from adapter_best ==="
"$TRAIN" training/minicpm5-1b-lora24/train_sft.py --config training/allagash-v2/config.json

echo "=== identity eval: base ==="
"$TRAIN" training/allagash-lora24/eval_identity.py \
  --model /workspace/models/MiniCPM5-1B/hf --label base \
  --out /workspace/run/identity-base-v2.json

echo "=== identity eval: adapter ==="
ADAPTER="$OUT/adapter_best"
[ -f "$ADAPTER/adapter_config.json" ] || ADAPTER="$OUT/adapter_final"
"$TRAIN" training/allagash-lora24/eval_identity.py \
  --model /workspace/models/MiniCPM5-1B/hf --adapter "$ADAPTER" \
  --label adapter --allagash --out /workspace/run/identity-adapter-v2.json

echo "=== export ==="
EXPORT=/workspace/export-allagash-v2
rm -rf "$EXPORT"
mkdir -p "$EXPORT/adapter_best" "$EXPORT/adapter_final" "$EXPORT/reports" "$EXPORT/logs"
cp -a "$OUT/adapter_best/." "$EXPORT/adapter_best/"
[ -d "$OUT/adapter_final" ] && cp -a "$OUT/adapter_final/." "$EXPORT/adapter_final/" || true
cp -a "$OUT"/metrics.json "$OUT"/run_manifest.json "$OUT"/train_log.jsonl "$OUT"/config.json "$EXPORT/" 2>/dev/null || true
cp -a "$OUT"/train.log "$EXPORT/logs/" 2>/dev/null || true
cp -a "$OUT"/*.json "$EXPORT/reports/" 2>/dev/null || true
cp -a "$DATA"/mix_manifest.json "$EXPORT/" 2>/dev/null || true
cp -a "$DATA"/data.lock.json "$EXPORT/" 2>/dev/null || true
cp -a /workspace/run/identity-*.json "$EXPORT/reports/" 2>/dev/null || true
cp -a /workspace/run/allagash-v2.log "$EXPORT/logs/" 2>/dev/null || true
( cd "$EXPORT" && find . -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
echo "=== $(date -u +%FT%TZ) ALLAGASH_V2_DONE ==="
