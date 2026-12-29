#!/bin/bash
# Ministral 3 3B comparison run on the temporary RTX 4090 pod.
set -euo pipefail
REPO=/workspace/repo
TRAIN=/workspace/venv-train/bin/python
OUT=/workspace/output/ministral-v2
export HF_HOME=/workspace/hf
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO
export GIT_COMMIT="$(git -C "$REPO" rev-parse HEAD)"
mkdir -p "$OUT" /workspace/run
exec > >(tee -a /workspace/run/ministral-v2.log) 2>&1
echo "=== $(date -u +%FT%TZ) start Ministral v2 ==="
cd "$REPO"
git pull -q

echo "=== dry run ==="
"$TRAIN" training/ministral-3b-lora24/train_sft.py --config training/ministral-3b-lora24/config.json --dry-run
echo "=== train Ministral ==="
"$TRAIN" training/ministral-3b-lora24/train_sft.py --config training/ministral-3b-lora24/config.json
echo "=== evals ==="
bash training/ministral-3b-lora24/run_evals.sh

EXPORT=/workspace/export-ministral-v2
rm -rf "$EXPORT"
mkdir -p "$EXPORT/adapter_best" "$EXPORT/adapter_final" "$EXPORT/reports" "$EXPORT/logs"
cp -a "$OUT/adapter_best/." "$EXPORT/adapter_best/"
[ -d "$OUT/adapter_final" ] && cp -a "$OUT/adapter_final/." "$EXPORT/adapter_final/" || true
cp -a "$OUT"/metrics.json "$OUT"/run_manifest.json "$OUT"/train_log.jsonl "$EXPORT/" 2>/dev/null || true
cp -a "$OUT"/train.log "$EXPORT/logs/" 2>/dev/null || true
cp -a /workspace/run/ministral-*.json "$EXPORT/reports/" 2>/dev/null || true
cp -a /workspace/run/ministral-v2.log "$EXPORT/logs/" 2>/dev/null || true
( cd "$EXPORT" && find . -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
echo "=== $(date -u +%FT%TZ) MINISTRAL_V2_DONE ==="
