#!/bin/bash
# Allagash (MiniCPM5-1B) identity + agentic computer-use LoRA r=24 SFT.
# Run on the A40 pod after /workspace/setup.sh has installed the environments and
# downloaded MiniCPM5-1B and the OLMo 3 7B identity teacher.
set -euo pipefail

REPO=/workspace/repo
TRAIN=/workspace/venv-train/bin/python
VLLM=/workspace/venv-vllm/bin/python
MODEL=/workspace/models/MiniCPM5-1B/hf
TEACHER=/workspace/models/Olmo-3-7B-Instruct
RUN=/workspace/run
DATA=/workspace/data
OUT=/workspace/output/allagash-lora24
export HF_HOME=/workspace/hf
export TOKENIZERS_PARALLELISM=false
# Transformers 5.27 otherwise fetches Hub kernels at model.train(); this run hit a 429.
export USE_HUB_KERNELS=NO

mkdir -p "$RUN" "$DATA" "$OUT" "$REPO/training/allagash-lora24/reports"
exec > >(tee -a "$RUN/run.log") 2>&1

echo "=== $(date -u +%FT%TZ) start ==="
cd "$REPO"
git fetch origin feat/allagash-identity
git checkout feat/allagash-identity
git rev-parse HEAD | tee "$RUN/commit.txt"
git log -1 --format='%h %s'

echo "=== fetch raw gui-wm shards ==="
if [ ! -f "$DATA/guiwm-preclean/train.jsonl" ]; then
  "$TRAIN" training/allagash-lora24/fetch_shards.py --out "$REPO/training/agentic-computer-use/raw/gui-wm/shards"
  echo "=== convert gui-wm shards ==="
  "$TRAIN" training/agentic-computer-use/scripts/convert_guiwm.py \
    --tokenizer-dir "$MODEL" --out-dir "$DATA/guiwm-preclean"
fi

echo "=== generate identity data (OLMo 3 7B, identity-v4) ==="
if [ ! -f "$DATA/identity/identity.train.jsonl" ]; then
  "$VLLM" tools/vl/identity.py --out "$DATA/identity" --model "$TEACHER" \
    --spec config/identity-v4.json --per-category 45 --none-share 0.25 --prefix identity
fi
echo "=== generate identity data (Allagash-only persona) ==="
if [ ! -f "$DATA/identity/identity-allagash.train.jsonl" ]; then
  "$VLLM" tools/vl/identity.py --out "$DATA/identity" --model "$TEACHER" \
    --spec config/identity-allagash-v4.json --per-category 25 --none-share 0.0 --prefix identity-allagash
fi

echo "=== build mixed dataset ==="
"$TRAIN" training/allagash-lora24/prepare_mixed_data.py \
  --converted "$DATA/guiwm-preclean" --identity "$DATA/identity" --out "$DATA/allagash-sft"

echo "=== validate and lock ==="
"$TRAIN" training/minicpm5-1b-lora24/validate_data.py \
  --config training/allagash-lora24/config.json \
  --data-dir "$DATA/allagash-sft" \
  --report training/allagash-lora24/reports/data-validation.json \
  --write-lock "$REPO/training/allagash-lora24/data.lock.json"
cp "$REPO/training/allagash-lora24/data.lock.json" "$DATA/allagash-sft/data.lock.json"

echo "=== dry run ==="
"$TRAIN" training/minicpm5-1b-lora24/train_sft.py --config training/allagash-lora24/config.json --dry-run

echo "=== train ==="
"$TRAIN" training/minicpm5-1b-lora24/train_sft.py --config training/allagash-lora24/config.json

echo "=== identity eval: base ==="
"$TRAIN" training/allagash-lora24/eval_identity.py --model "$MODEL" --label base \
  --out "$RUN/identity-base.json"

echo "=== identity eval: adapter ==="
ADAPTER="$OUT/adapter_best"
[ -f "$ADAPTER/adapter_config.json" ] || ADAPTER="$OUT/adapter_final"
"$TRAIN" training/allagash-lora24/eval_identity.py --model "$MODEL" --adapter "$ADAPTER" \
  --label adapter --allagash --out "$RUN/identity-adapter.json"

echo "=== export artifacts ==="
EXPORT=/workspace/export
rm -rf "$EXPORT"
mkdir -p "$EXPORT/adapter_best" "$EXPORT/adapter_final" "$EXPORT/reports" "$EXPORT/logs"
cp -a "$OUT/adapter_best/." "$EXPORT/adapter_best/"
[ -d "$OUT/adapter_final" ] && cp -a "$OUT/adapter_final/." "$EXPORT/adapter_final/" || true
cp -a "$OUT"/run_manifest.json "$OUT"/metrics.json "$OUT"/train_log.jsonl "$OUT"/eval_generations.jsonl "$OUT"/config.resolved.json "$EXPORT/" 2>/dev/null || true
cp -a "$OUT"/train.log "$EXPORT/logs/" 2>/dev/null || true
cp -a "$RUN"/*.json "$RUN"/commit.txt "$EXPORT/reports/" 2>/dev/null || true
cp -a "$REPO/training/allagash-lora24/reports/." "$EXPORT/reports/" 2>/dev/null || true
cp -a "$DATA/allagash-sft/mix_manifest.json" "$EXPORT/" 2>/dev/null || true
cp -a "$DATA/allagash-sft/data.lock.json" "$EXPORT/" 2>/dev/null || true
( cd "$EXPORT" && find . -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
# Serve the artifacts on the pod's HTTP port so the lead can retrieve them without a file-transfer tool.
cd "$EXPORT"
nohup "$TRAIN" -m http.server 8000 > "$RUN/http.log" 2>&1 &
echo "=== $(date -u +%FT%TZ) RUN_DONE ==="
