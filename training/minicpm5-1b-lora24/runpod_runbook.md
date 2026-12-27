# RunPod runbook: MiniCPM5-1B LoRA rank 24 SFT

**Status: plan only. No pod, volume or paid resource was created. No money was spent.**
Do not create anything until Hayven says go on the shape and price in this file.

Everything below was prepared December 27, 2026. Prices and stock were read live from
the Runpod MCP catalog at 1:38 PM Eastern and can change; confirm the quoted rate and
stock in the console at creation time. The account balance read at the same time was
**$13.496** (`PREPAID`). The recommended hard cap for this run is **$10**, with an
expected all-in cost of **$2.00 to $4.20** (about $3 at the planning midpoint) and a
6.5-hour timer. The clean 2,713-row data has more tokens than the first draft, so this
plan supersedes the earlier $1.00 to $2.75 estimate.

## 1. Recommended shape

| Rank | GPU | VRAM | Hourly price (read 2026-12-27 1:38 PM ET) | Stock / data center at read | Notes |
| --- | --- | ---: | --- | --- | --- |
| Primary | NVIDIA A40 (secure cloud) | 48 GB | **$0.59/hr** | LOW, CA-MTL-1 | 48 GB headroom, secure cloud, cheapest secure option in this class; host CUDA 13.2; min 9 vCPU, 50 GB host RAM |
| Fallback (cheapest) | RTX 4090 (community cloud) | 24 GB | **$0.34/hr** | LOW, EU-RO-1 | Sufficient VRAM; community cloud; host CUDA 13.0/13.2; min 16 vCPU, 50 GB host RAM |
| Fallback (secure) | RTX 4090 (secure cloud) | 24 GB | **$0.89/hr** | LOW, EU-RO-1 | Same card on secure cloud; pricier than the A40 |
| Not available | L40S 48 GB | 48 GB | $1.09/hr secure | NONE | Do not plan on it |
| Not available | RTX A6000 48 GB | 48 GB | $0.69/hr secure | NONE | Do not plan on it |

Source: Runpod MCP `get-gpu-type` reads for `NVIDIA A40`, `NVIDIA GeForce RTX 4090`,
`NVIDIA L40S` and `NVIDIA RTX A6000` with `include: ["AVAILABILITY"]`,
`product: ["POD"]`, at 1:38 PM ET on 2026-12-27. Stock was LOW (not zero) for the A40
in CA-MTL-1 and the RTX 4090 in EU-RO-1. Re-read the catalog at creation; if both are
out of stock, wait rather than switching to a different card without a new price check.

**Recommendation:** A40 48 GB on secure cloud in CA-MTL-1 at $0.59/hr. It costs
$0.22/hr less than the secure RTX 4090, has twice the VRAM for headroom, and the
Krummholz 1.0 safety stage already ran on an A40. The RTX 4090 at $0.34/hr is the
budget fallback and fits comfortably at the planned batch size.

Data center choice matters for storage. CA-MTL-1 supports HIGH_PERFORMANCE network
volumes at **$0.14/GB-month** only; EU-RO-1 supports STANDARD at **$0.09/GB-month**
(`list-data-centers` read, same time). Pod disk is **$0.10/GB-month** while running and
a stopped volume disk is **$0.20/GB-month**. An existing 300 GB HIGH_PERFORMANCE volume
`stage4-four-task` sits in CA-MTL-1; it is not part of this experiment, so do not
attach or touch it.

## 2. VRAM estimate

Measured model facts: 1,080,632,832 parameters, BF16, 24 layers, hidden 1536, vocab
130,560, 16 attention heads, 2 KV heads, head dim 128. LoRA r=24 on all seven
projections gives 16,809,984 trainable parameters (1.556 percent of base).

| Component | Estimate |
| --- | ---: |
| BF16 base weights | 2.16 GB |
| LoRA weights (FP32), gradients and AdamW states | about 0.27 GB |
| Logits at batch 2 x 4096 x 130,560 (BF16) | about 2.14 GB |
| Cross-entropy / loss workspace (if upcast to FP32) | up to about 4.3 GB |
| Activations with gradient checkpointing (batch 2, 4096 tokens) | about 1 to 2 GB |
| CUDA context, allocator fragmentation and buffers | about 1 to 2 GB |
| **Estimated peak** | **about 10 to 14 GB** |

A 24 GB card is sufficient; 48 GB gives comfortable headroom and allows batch 4 later.
The run records `max_allocated_gb` and `max_reserved_gb` in `run_manifest.json`; use
those measured numbers to update this table for future runs. If memory is tight, lower
`per_device_train_batch_size` to 1 and raise `gradient_accumulation_steps` to 16 to keep
the effective batch at 16; do not truncate rows.

## 3. Time and cost estimate

Measured on the final clean `train.jsonl` and `val.jsonl` (validation 0 errors,
0 warnings; hashes and counts in `reports/data-validation.json` and `data.lock.json`):

- Train: 2,713 rows, 8,411,316 tokens (mean 3,100.4; p50 3,090; p90 3,980; p95 3,991;
  p99 3,996; max 4,000; 0 over 4096). Includes 1,865 clean rows and 848 flagged
  recovery/exploratory branch rows (581 failure, 238 success, 29 partial outcomes).
- Val: 536 rows, 1,513,025 tokens (mean 2,822.8; p50 2,983; p95 3,867; max 3,991;
  0 over 4096). Success 487, partial 49; no failure rows.
- Effective batch 16, 3 epochs: 170 optimizer steps per epoch, 510 steps total,
  25,233,948 training tokens. Base eval plus three epoch-end evals is 4 x 1,513,025 =
  6,052,100 eval tokens. The 16-row generation check adds at most 16 x 192 new
  tokens. Total model tokens processed is about 31.3M.

Assumed throughput (to be measured in the run and recorded as `mean_input_tokens_per_second`):
A40 48 GB **1,500 to 3,000 input tokens/s**; RTX 4090 **1,800 to 3,500 tokens/s**.
These are planning assumptions for a 1B model with a 130k vocabulary, LoRA and gradient
checkpointing; the first 5-step sanity run gives the real number.

| Stage | A40 48 GB | RTX 4090 |
| --- | ---: | ---: |
| Setup: pip, 2.16 GB model, validation, dry run, 5-step sanity | 0.4 to 0.7 h | 0.4 to 0.7 h |
| Training, 25.2M tokens | 2.3 to 4.7 h | 2.0 to 3.9 h |
| 4 eval passes, 6.05M tokens | 0.6 to 1.1 h | 0.5 to 0.9 h |
| Generation check (16 rows, up to 192 new tokens) | 0.05 to 0.1 h | 0.05 to 0.1 h |
| **Pod time, expected** | **3.4 to 6.6 h** | **2.9 to 5.6 h** |

| Plan | Expected cost | Notes |
| --- | ---: | --- |
| A40 48 GB secure, $0.59/hr | **$2.00 to $3.90** | Recommended |
| RTX 4090 community, $0.34/hr | **$1.00 to $1.90** | Cheapest; community cloud |
| RTX 4090 secure, $0.89/hr | **$2.60 to $5.00** | Secure fallback |
| 60 GB container disk, about 4 to 7 h | about $0.03 to $0.06 | $0.10/GB-month while running |
| 20 GB A40 volume in CA-MTL-1 (HP, $0.14/GB-month) | about $0.09/day if prorated; $2.80/month if kept | Recommended for checkpoint safety; delete after download |
| 20 GB RTX 4090 volume in EU-RO-1 (standard, $0.09/GB-month) | about $0.06/day; $1.80/month | Alternative if using the 4090 |
| **All-in expected, A40** | **$2.00 to $4.20** | Before any retry or overrun; about $3 at the midpoint |

One epoch is about 8.41M tokens, roughly 47 to 93 minutes on the A40 at 1,500 to
3,000 tokens/s. Each eval pass is about 9 to 19 minutes; the base eval and the first
epoch-end eval therefore put the first useful learning-curve point at about 1 to 2
hours after training starts.

If the measured throughput is 1,000 tokens/s instead, training plus eval is about
8.7 hours and the A40 GPU cost is about $5.10 plus setup; still under the $10 cap but
past the timer. In that case stop after epoch 2 (about 5.8 hours), keep
`adapter_best` and the epoch-2 checkpoint, and review before deciding whether a
longer run is worth another go. Set a phone timer for 6.5 hours when the pod starts;
do not rely on any auto-stop flag as a billing guarantee.

## 4. Approval gate

Before any spend, get Hayven's explicit go on:

1. GPU and data center: A40 48 GB secure in CA-MTL-1 at $0.59/hr (recommended) or
   RTX 4090 in EU-RO-1 at $0.34/hr community / $0.89/hr secure.
2. A 20 GB network volume in the same data center (recommended for checkpoints), or
   container disk only with immediate artifact upload. A volume is billable until
   deleted.
3. Hard cap of **$10** and a 6.5-hour timer; expected spend $2.00 to $4.20 on the A40
   (about $1.00 to $1.90 on the RTX 4090 community card).
4. The data is final and clean: validation 0 errors, no duplicates, email redacted,
   and the data lock written. Do not launch while the validator reports errors.
5. Code transfer: the branch is not pushed. Either push `feat/minicpm5-agentic-sft`
   after review, or upload the experiment directory archive with `runpodctl send`.
6. The run stays SFT only. No quantization, merge, preference tuning or benchmark
   claims in this job.

## 5. What to upload and download

The worktree branch `feat/minicpm5-agentic-sft` is local only. It was not pushed.

**Code (choose one):**

- After review and approval, push the branch from the worktree, then on the pod:
  `git clone --branch feat/minicpm5-agentic-sft https://github.com/hayvenmjackson/krummholz-llms-alpha.git /workspace/krummholz-llms-alpha`
- Or, without pushing, tar the experiment directory on Windows and transfer it with
  `runpodctl send` (or scp if SSH is configured):

```powershell
tar -czf minicpm5-agentic-sft.tgz training\minicpm5-1b-lora24
runpodctl send minicpm5-agentic-sft.tgz
# On the pod: runpodctl receive <code>; tar -xzf minicpm5-agentic-sft.tgz
```

**Data:** raw data stays outside git. Upload `train.jsonl` and `val.jsonl` (about 12 MB
and 2.2 MB) plus `DATASET_CARD.md`, `SCHEMA.md` and `MANIFEST.json`:

```powershell
runpodctl send C:\Users\hayve\DATASETS\agentic-computer-use\train.jsonl
runpodctl send C:\Users\hayve\DATASETS\agentic-computer-use\val.jsonl
```

On the pod, receive into `/workspace/data/agentic-computer-use/`. Verify SHA-256
against `data.lock.json` (or re-run the validator with `--write-lock` on the pod).

**Model:** download the pinned revision on the pod. Do not copy the partial local
download; the pod's link is faster and the hash is pinned:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "openbmb/MiniCPM5-1B",
    revision="ac83f813ba7da263c51a9f3ec37c2072597e54af",
    local_dir="/workspace/models/MiniCPM5-1B/hf",
    allow_patterns=["*.json", "*.jinja", "*.safetensors", "README.md", "tokenizer*"],
)
PY
sha256sum /workspace/models/MiniCPM5-1B/hf/model-00000-of-00001.safetensors
# expect 7ab8fd86563125929be78aeec8cb3969c7ed2ead3be1ab9d3ec0a9fa69c8660d
```

The GGUF Q4 file is not needed for training; it is for later local inference tests.
Leave the downloaded model files untouched.

**Artifacts to download:** the run directory contains `adapter_final/` (about 34 MB),
`adapter_best/` (if a post-training checkpoint improved), `checkpoint-step-*`,
`run_manifest.json`, `metrics.json`, `train_log.jsonl`, `train.log`,
`config.resolved.json` and `eval_generations.jsonl`. Download the whole directory
(or tar it) to:

`C:\Users\hayve\Models\adapters\minicpm5-1b-agentic-lora24-v1\`

Verify SHA-256 of `adapter_model.safetensors` and `adapter_config.json` against
`run_manifest.json` before deleting the pod. Do not publish the adapter or merge it
into the base until the evaluation and license review are done.

```powershell
# after receiving artifacts.tgz from the pod
Expand-Archive -Path artifacts.zip -DestinationPath C:\Users\hayve\Models\adapters\minicpm5-1b-agentic-lora24-v1
```

If using `runpodctl send` on the pod, the transfer produces a code that the local
`runpodctl receive <code>` consumes. `runpodctl` supports the file transfer; the
Runpod MCP tools do not.

## 6. Pod setup and run (Linux shell on the pod)

Assumes a PyTorch/CUDA pod image with Python 3.12 or 3.13. Use the exact host CUDA
reported by the card: A40 hosts reported CUDA 13.2, RTX 4090 hosts reported 13.0/13.2.
The cu130 PyTorch wheel index has `torch==2.14.1+cu130` (verified 2026-12-27).

```bash
set -euo pipefail
cd /workspace/krummholz-llms-alpha        # after clone or archive extraction
python --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# 1. Environment (about 5-10 min)
python -m pip install --upgrade pip
python -m pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r training/minicpm5-1b-lora24/requirements-gpu.txt
python -c "import torch, transformers, peft; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported(), transformers.__version__, peft.__version__)"
# require: True True

# 2. Model (about 1-2 min on the pod link)
mkdir -p /workspace/models /workspace/data/agentic-computer-use /workspace/runs
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("openbmb/MiniCPM5-1B", revision="ac83f813ba7da263c51a9f3ec37c2072597e54af",
                  local_dir="/workspace/models/MiniCPM5-1B/hf")
PY
sha256sum /workspace/models/MiniCPM5-1B/hf/model-00000-of-00001.safetensors
# expect 7ab8fd86563125929be78aeec8cb3969c7ed2ead3be1ab9d3ec0a9fa69c8660d

# 3. Data: receive train.jsonl, val.jsonl and SCHEMA/DATASET_CARD/MANIFEST into
#    /workspace/data/agentic-computer-use/, then validate and write the lock.
python training/minicpm5-1b-lora24/validate_data.py \
  --data-dir /workspace/data/agentic-computer-use \
  --tokenizer-dir /workspace/models/MiniCPM5-1B/hf \
  --report training/minicpm5-1b-lora24/reports/data-validation.json \
  --write-lock training/minicpm5-1b-lora24/data.lock.json
# require status PASS and 0 errors before proceeding

# 4. Dry run: config, hash, lock, template, length and step plan; no weights loaded
python training/minicpm5-1b-lora24/train_sft.py --dry-run \
  --data-dir /workspace/data/agentic-computer-use \
  --model /workspace/models/MiniCPM5-1B/hf

# 5. Five-step GPU sanity run (about 2-5 min, cents). Confirms BF16, memory,
#    speed, eval, generation check and adapter saving before the full run.
mkdir -p /workspace/runs
python training/minicpm5-1b-lora24/train_sft.py \
  --data-dir /workspace/data/agentic-computer-use \
  --model /workspace/models/MiniCPM5-1B/hf \
  --output-dir /workspace/runs/sanity-$(date +%H%M) \
  --max-steps 5
# read: mean_input_tokens_per_second, max_allocated_gb, loss, final adapter

# 6. Full run, detached, with a log file
RUN=/workspace/runs/minicpm5-1b-agentic-lora24-v1
mkdir -p "$RUN"
nohup python training/minicpm5-1b-lora24/train_sft.py \
  --data-dir /workspace/data/agentic-computer-use \
  --model /workspace/models/MiniCPM5-1B/hf \
  --output-dir "$RUN" \
  > "$RUN/stdout.log" 2>&1 &
echo "PID=$!"
```

The sanity run writes its own `run_manifest.json`; check that `max_allocated_gb` is
below about 20 GB on the 24 GB card before starting the full run. If it is above 20 GB
on a 4090, set `per_device_train_batch_size` to 1 and `gradient_accumulation_steps` to
16 in a copy of `config.json` and record the change; do not change the data.

## 7. Monitoring and abort criteria

```bash
tail -f /workspace/runs/minicpm5-1b-agentic-lora24-v1/train.log
watch -n 10 nvidia-smi
# in another shell, after the first eval:
python -c "import json; m=json.load(open('/workspace/runs/minicpm5-1b-agentic-lora24-v1/run_manifest.json')); print(m['status'], m['training'].get('completed_steps'), m['metrics'].get('base_val'), m['metrics'].get('final'))"
```

Expected cadence: base eval (about 9 to 19 minutes), then 3 epochs of about 170 steps
each with an eval and checkpoint at each epoch end, then the final adapter and the
16-row generation check. At 1,500 to 3,000 tokens/s, expect one epoch in about 47 to
93 minutes on the A40. Log lines show loss, LR, grad norm, tokens/s and seconds per
step; the manifest records peak VRAM and elapsed time.

Abort and diagnose (do not let it run blindly) if any of these occur:

- Loss is non-finite. The script raises and writes `adapter_interrupted/` if a step
  completed; check the log and manifest.
- Val loss rises for two consecutive evals while train loss falls (overfitting).
  The best checkpoint is kept, but stop and review before spending more.
- OOM. Reduce batch to 1 and raise accumulation to 16, or lower `max_seq_length`
  only with a new data validation. Do not silently truncate data.
- Sustained throughput below 500 tokens/s or repeated pod/GPU errors. Stop and
  reassess; do not leave the pod idle while debugging.
- Disk full (unlikely: 60 GB disk; model 2.2 GB, data under 20 MB, checkpoints under
  1 GB). Check `df -h`.
- The process exits with a nonzero code: read `run_manifest.json` (`status`,
  `errors`), `stdout.log` and `train.log`; the adapter is saved on interruption only
  when at least one step completed.

The script never stops or terminates the pod. Stopping billing is a separate operator
action.

## 8. Finish, download and shut down

```bash
RUN=/workspace/runs/minicpm5-1b-agentic-lora24-v1
ls -lh "$RUN" "$RUN/adapter_final"
sha256sum "$RUN/adapter_final/adapter_model.safetensors" "$RUN/adapter_final/adapter_config.json"
# compare with run_manifest.json artifacts.adapter_final.files
tar -czf /workspace/runs/minicpm5-1b-agentic-lora24-v1-artifacts.tgz -C "$RUN" .
runpodctl send /workspace/runs/minicpm5-1b-agentic-lora24-v1-artifacts.tgz
```

On Windows, receive the archive, extract to
`C:\Users\hayve\Models\adapters\minicpm5-1b-agentic-lora24-v1\`, verify the adapter
hashes against `run_manifest.json`, and keep the manifest, metrics, logs and
generations. Then stop or terminate the pod in the Runpod console (or with the
operator's tool). Confirm in the console that the pod is stopped. Container disk is
erased on stop. If a network volume was used, download the artifacts and delete the
volume; a stopped volume still bills at $0.20/GB-month. If the pod is left running
and idle, it keeps billing at the GPU rate.

## 9. Risk controls

- No spend without Hayven's go on the exact shape, data center and price above.
  Re-read the catalog and balance immediately before creating; if the price changed,
  restate it and wait for a new go.
- Hard cap $10 and a 6.5-hour timer. Expected cost $2.00 to $4.20 on the A40 (about
  $1.00 to $1.90 on the RTX 4090 community card). Stop at $10 or at 6.5 hours,
  whichever comes first, even if incomplete; checkpoints are on the volume. If
  throughput is near 1,000 tokens/s, plan to stop after epoch 2 at about 5.8 hours and
  keep `adapter_best`.
- No auto-stop flag is treated as a billing guarantee. The training script does not
  stop the pod. A person or the authorized operator stops it.
- Data: only `train.jsonl` and `val.jsonl` with a passing validator run and clean
  split. Do not train while duplicate-content or PII errors remain. Do not add
  evaluation sets to training. Do not add closed-model CoT or Claude-generated training
  text. Confirm the dataset card, licenses and hashes before launch.
- Model: pinned revision and SHA-256 for weights, config, tokenizer and chat template;
  `trust_remote_code=False`; local files only; base directory never written.
- Reproducibility: config, data hash lock, model hashes, environment, git commit and
  per-step metrics are recorded in the output. Keep `run_manifest.json` with the
  adapter.
- Scope: SFT only. No quantization, merge, preference tuning, RL, benchmark claims or
  public release in this job.
- Privacy: no client data in the run; no secrets in logs; do not paste API keys into
  the transcript. The dataset's email issue must be fixed before training.
- If the pod fails or the run is interrupted: artifacts and partial adapters are
  written to the volume; download them before stopping, then decide whether a retry
  is worth the cost. A retry is a new approval if the expected cost changes materially.

## 10. Post-run steps (not part of this job)

1. Compare base and SFT adapters on the held-out suite, not only val loss. Report
   confidence intervals and failure cases; do not invent benchmark numbers.
2. Inspect `eval_generations.jsonl` for tool-call formatting, wrong-element clicks,
   missing `<think>` behavior and stop-token failures.
3. Decide on a second epoch or a data expansion (full trajectories, more apps) based
   on val and generation evidence.
4. Only after review: merge the adapter for redistribution, quantize to GGUF, test on
   the phone, update the model card and provenance, and run the release gates.
