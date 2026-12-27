# MiniCPM5-1B LoRA rank 24 SFT: agentic computer use

First post-training experiment for Krummholz AI, prepared December 27, 2026.
This directory contains the training configuration, runnable Transformers + PEFT
trainer, data validator/format adapter, CPU dry run and smoke test, and the RunPod
runbook for the agentic computer-use dataset.

No paid resources were created and no training was launched. Local testing used
CPU only. The real BF16 MiniCPM5-1B weights are 2.16 GB and require a 24 GB+ GPU;
the local machine has no NVIDIA GPU and 7.7 GB RAM.

## At a glance

| Item | Value |
| --- | --- |
| Base model | `openbmb/MiniCPM5-1B`, BF16, Apache 2.0 |
| Pinned revision | `ac83f813ba7da263c51a9f3ec37c2072597e54af` (2026-11-09) |
| Architecture | Standard `LlamaForCausalLM`, 24 layers, 1,080,632,832 params (679,552,512 non-embedding) |
| Context | 131,072 native; this run trains at `max_seq_length = 4096` |
| Adapter | LoRA `r = 24`, `lora_alpha = 48`, dropout `0.05`, `bias = none` |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Trainable params | 16,809,984 (1.556 percent of base), about 33.6 MB in BF16 |
| Precision | BF16 base, FP32 LoRA weights and AdamW states, no quantization, no QLoRA |
| Optimizer | AdamW, LR `2e-4`, cosine decay, 3 percent warmup, grad clip 1.0, weight decay 0.0 |
| Schedule | 3 epochs, per-device batch 2, gradient accumulation 8 (effective batch 16) |
| Evaluation | val loss, perplexity, supervised-token accuracy at start and every epoch end; best adapter by val loss; 16-row greedy next-action check |
| Saving | adapter only, never base weights; `adapter_final`, `adapter_best`, `checkpoint-step-N`, `adapter_interrupted` on failure |
| Seed | 42 (data shuffle seed 42) |
| Data | `agentic-computer-use`: `train.jsonl` 2,713 rows / 8,411,316 tokens (mean 3,100; p95 3,991; max 4,000); `val.jsonl` 536 rows / 1,513,025 tokens (mean 2,823; p95 3,867; max 3,991); 0 rows over 4096; canonical schema `agentic-sft-v1`; raw data stays outside git |
| Data hashes | train `de0cc3658ed8a5f005beeef1a610d97b6c668a7229b7fc73632e65762a4b62a1`; val `5d6aeed6184261127b74b8aabc5d77c1d11a3d6d8bf437e9e9b24a487bb763ed`; pinned in `data.lock.json` |
| Steps | 170 optimizer steps per epoch, 510 for 3 epochs; base eval plus 3 epoch-end evals |

## Files

| Path | Purpose |
| --- | --- |
| `config.json` | Primary BF16 LoRA r=24 experiment config, with pinned model file hashes and an explanatory `notes` block |
| `data_contract.py` | Schema constants, row validation, official chat-template rendering, assistant-only label mask, XML tool-call parser, coverage and length statistics |
| `validate_data.py` | Data validator and format adapter: schema, roles, tool calls, split leakage, real-tokenizer length distribution, template round-trip, coverage, PII signals; optional `--write-ready`, `--write-lock`, `--dump-rendered` |
| `train_sft.py` | Runnable custom training loop (Transformers + PEFT) with dry-run, training, eval, generation check, adapter saving, run manifest and crash-safe checkpoints |
| `smoke_test.py` | CPU smoke test: config invariants, schema, real-tokenizer template and mask checks, one-step tiny random-Llama LoRA run through the real CLI, adapter reload and base-pollution checks |
| `tests/test_minicpm5_sft.py` | Fast unit tests (no tokenizer, torch or model weights) for config, contract, lock, plan and hygiene rules |
| `samples/` | Synthetic fixtures used only by tests, never for training |
| `reports/` | Committed evidence: smoke test result, sample validation, full-data validation once the data lands |
| `runpod_runbook.md` | GPU choice, VRAM estimate, live prices, GPU-hour and cost estimate, setup, upload/download and risk controls |
| `requirements-gpu.txt` | Pinned GPU pod environment |
| `data.lock.json` | Hash lock written by `validate_data.py --write-lock`; `train_sft.py` enforces it when present |

The RunPod runbook is the only place with paid-resource instructions. Nothing in
this directory creates, starts or stops a pod.

## Hardware requirements

- **Primary target: 24 GB+ NVIDIA GPU with BF16 support.** An RTX 4090 24 GB or an
  A40 48 GB is sufficient. Estimated peak VRAM is 10 to 14 GB at `max_seq_length = 4096`,
  per-device batch 2, gradient checkpointing and BF16 (see `runpod_runbook.md` for
  the accounting). More headroom (48 GB) allows batch 4 later; the config keeps batch 2
  so the same config runs on both cards.
- **Host:** 16+ vCPU, at least 50 GB host RAM required by the Runpod catalog for the
  A40 and RTX 4090 at the time of writing, 60 GB+ container disk (model 2.2 GB,
  datasets and checkpoints well under 5 GB, plus the Python environment and caches).
- **Local machine:** no GPU is needed for the validator, dry run, unit tests or CPU
  smoke test. The smoke test builds a random tiny Llama (about 17M params) with the
  real tokenizer, so it tests the pipeline, not MiniCPM5-1B weight quality.
- **Disk:** local model 2.16 GB BF16 plus 0.69 GB Q4 GGUF, dataset, and 33.6 MB adapter.

## Exact local commands (PowerShell)

Run from the worktree root:
`C:\Users\hayve\OneDrive\Documents\deepseek-harness\default-workspace\worktrees\minicpm5-agentic-sft`

Set the paths once:

```powershell
$Exp = "training\minicpm5-1b-lora24"
$Model = "C:\Users\hayve\Models\MiniCPM5-1B\hf"
$Data = "C:\Users\hayve\DATASETS\agentic-computer-use"
```

1. Validate the real dataset and write the hash lock (no GPU, no model weights):

```powershell
python "$Exp\validate_data.py" `
  --data-dir $Data `
  --tokenizer-dir $Model `
  --report "$Exp\reports\data-validation.json" `
  --write-lock "$Exp\data.lock.json"
```

The validator prints a summary and writes `reports/data-validation.json` and
`reports/data-validation.md`. It fails nonzero on schema, leakage, template or
length-budget errors. Overlong rows are dropped by policy and counted.

2. Dry run the trainer (verifies config, model/config/tokenizer/template hashes,
data lock, rendering, label spans and the step plan; loads no weights):

```powershell
python "$Exp\train_sft.py" --dry-run --data-dir $Data --model $Model
```

If the BF16 weight file is still downloading, add `--skip-weight-check` to verify
only the tokenizer, template and config hashes. Do not use that flag for a real run.

3. Run the fast unit tests:

```powershell
python -m unittest discover -s "$Exp\tests" -v
```

4. Run the CPU smoke test (about 2 minutes; uses the real tokenizer and a random tiny
   Llama, not MiniCPM5-1B weights). Use the tokenizer reference copy if present, or
   point at the local model directory:

```powershell
$Tok = "$Exp\.scratch\tokenizer-ref"
if (-not (Test-Path $Tok)) { $Tok = $Model }
python "$Exp\smoke_test.py" --tokenizer-dir $Tok --report "$Exp\reports\smoke-test.json"
```

The smoke test writes `reports/smoke-test.json` and prints 25 checks. It exits
nonzero if any check fails.

## Exact pod commands

All GPU commands are in `runpod_runbook.md`. The short version, after the pod is
created with Hayven's approval and the repository/branch or an archive of this
directory is on the pod:

```bash
cd /workspace/krummholz-llms-alpha
python -m pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r training/minicpm5-1b-lora24/requirements-gpu.txt
hf download openbmb/MiniCPM5-1B --revision ac83f813ba7da263c51a9f3ec37c2072597e54af \
  --local-dir /workspace/models/MiniCPM5-1B/hf
python training/minicpm5-1b-lora24/validate_data.py \
  --data-dir /workspace/data/agentic-computer-use \
  --tokenizer-dir /workspace/models/MiniCPM5-1B/hf \
  --report training/minicpm5-1b-lora24/reports/data-validation.json \
  --write-lock training/minicpm5-1b-lora24/data.lock.json
python training/minicpm5-1b-lora24/train_sft.py --dry-run \
  --data-dir /workspace/data/agentic-computer-use \
  --model /workspace/models/MiniCPM5-1B/hf
nohup python training/minicpm5-1b-lora24/train_sft.py \
  --data-dir /workspace/data/agentic-computer-use \
  --model /workspace/models/MiniCPM5-1B/hf \
  --output-dir /workspace/runs/minicpm5-1b-agentic-lora24-v1 \
  > /workspace/runs/minicpm5-1b-agentic-lora24-v1.stdout.log 2>&1 &
```

The runbook covers the sanity run, monitoring, artifact download, volume choice and
pod shutdown. The training script never stops the pod.

## What the first run will do

1. Verify the pinned model files (SHA-256 for weights, config, tokenizer, chat
   template) and load MiniCPM5-1B in BF16 on the GPU with SDPA attention.
2. Attach LoRA r=24 / alpha=48 to all seven projection families. Base parameters stay
   frozen; 16,809,984 adapter parameters are trained.
3. Render every row with the **official** MiniCPM5 chat template, including the tools
   block in the system prompt and tool results as `<tool_response>`. Supervise only
   the assistant content in each assistant turn through its closing `<|im_end|>`
   (EOS 130073). Mask the system prompt, tool definitions, user turns, tool
   responses, `<|im_start|>assistant` headers and the newline after `<|im_end|>`.
4. Right-pad batches with `</s>` (id 1), pad length to a multiple of 8, labels `-100`
   on padding, attention mask 0 on padding. Rows longer than 4096 tokens are dropped
   and counted, never silently truncated.
5. Run a base-state val evaluation, then train 3 epochs (170 optimizer steps per
   epoch, 510 total) with AdamW, cosine decay, 3 percent warmup and gradient
   checkpointing. Evaluate val loss, perplexity and supervised-token accuracy at each
   epoch end; keep the best adapter by val loss and a checkpoint at each epoch end.
6. Run a 16-row greedy next-action check: prompt up to the first assistant turn in
   no-think mode and compare the generated tool call (or text) with the gold next
   turn. This is a small development signal, not a benchmark.
7. Save only the adapter and a run manifest with config, data hashes, model hashes,
   environment, git commit, metrics history and artifact hashes. The base model
   directory is never written.

## Data contract

Canonical format `agentic-sft-v1`, one JSON object per line. The dataset card and
`SCHEMA.md` live with the data in `C:\Users\hayve\DATASETS\agentic-computer-use`;
raw data is not committed here.

```json
{
  "id": "unique-stable-id",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "", "reasoning_content": "...",
     "tool_calls": [{"type": "function", "function": {"name": "click_element", "arguments": {"element_id": "e12"}}}]},
    {"role": "tool", "name": "click_element", "content": "..."},
    {"role": "assistant", "content": "final answer"}
  ],
  "tools": [{"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}],
  "meta": {"source": "...", "license": "...", "license_url": "...", "split": "train",
           "category": "desktop_a11y", "task_type": "next_action", "app": "...",
           "task_id": "...", "trajectory_id": "...", "actions": ["click_element"],
           "n_steps": 1, "provenance": "Qwen3.8-27B walker ...", "outcome": "...",
           "kind": "next_action", "source_split": "...", "converted_at": "2026-12-27"}
}
```

Rules enforced by `validate_data.py` and rechecked by `train_sft.py`:

- `id` unique; `messages` non-empty; system only first; first non-system turn user.
- Assistant tool calls use the OpenAI shape with a **dict** `arguments` (the template
  calls `.items()`). Tool names must be defined in `tools`; required arguments must
  be present. Inline `<function` XML in content is rejected; use `tool_calls`.
- Every tool call is followed immediately by matching `role: "tool"` messages in
  order, with `name` equal to the call name. Tool results use role `tool` so the
  template keeps `<think>` blocks on every assistant turn after the last user query.
- **Two kinds**, marked by `meta.kind`:
  - `next_action`: a prefix ending on an assistant `tool_calls` turn with **no** tool
    response. That final unanswered tool call is the prediction target and is allowed.
    This is the bulk of the step-level data.
  - `trajectory`: a complete loop ending with an assistant final text message (or a
    finish-style tool call as the last message). Every non-final tool call must be
    followed by its tool responses.
- `reasoning_content` is optional and only for source-derived open-weight text
  (currently Qwen3.8-27B walker text). It is rendered as `<think>...</think>`.
  `<think>` and `</think>` must not appear inside assistant content. Closed-model CoT
  is not allowed.
- No reserved template tokens (`<|im_start|>`, `<|im_end|>`, `<s>`, `</s>`, `<unk>`,
  `<|im_sep|>`) inside content; no images or base64 (text-only model).
- `meta.source`, `meta.license` required; `meta.split` must match the file; `meta` is
  the canonical key (`metadata` is accepted only as a legacy alias).
- Train/val must not overlap by `id`, identical content, `task_id` or `trajectory_id`.
  Keep every action row from a trajectory in one split.

The first run uses `train.jsonl`: 2,713 rows, which is 1,865 clean rows plus 848
flagged recovery/exploratory branch rows (outcomes 1,810 success, 620 failure, 283
partial). `train_clean.jsonl` (1,865 rows, the clean-only slice) is present for a
later ablation and is not selected by `config.json`. `val.jsonl` is 536 clean held-out
rows (487 success, 49 partial; no failure rows), and its app mix differs from train
(see the report). `samples.jsonl` is a 32-row review sample; it is not used for
training and overlaps train and val, so do not add it to either split.

### Template quirks verified against the pinned tokenizer

These were tested with the real `tokenizer.json` and `chat_template.jinja` at revision
`ac83f813...` (see `reports/` and the report `research/agents/08-minicpm5-lora24.md`):

- Do **not** pass `has_tool_sep=True` to the template. In this revision it suppresses
  all tool-call XML (the `<tool_sep>` interleaving path is lost to Jinja loop scoping).
  The default rendering emits each structured tool call exactly once.
- `apply_chat_template` renders `<|im_start|>assistant\n`, then optional
  `<think>reasoning</think>\n\n`, then content and tool XML, then `<|im_end|>\n`.
  The assistant header is supplied by the prompt at inference, so it is masked; the
  closing `<|im_end|>` is supervised so the model learns to stop.
- The system prompt includes a `<function name="function-name">` usage example.
  Validation counts tool XML only inside assistant spans, never in the tools block.
- Special token ids: `<s>` 0, `</s>` 1, `<|im_start|>` 130072, `<|im_end|>` 130073.
  Generation uses EOS ids `[1, 130073]` from `config.json`; we decode with
  `skip_special_tokens=False` for the XML parser so `<function`, `<param` and CDATA
  survive.

## Config rationale

- **Rank 24 and alpha 48** (scale 2.0) follow the task requirement and sit above the
  earlier Atlantic Lite SFT adapters (r=8 and r=16). 16.81M trainable parameters is
  1.556 percent of the 1.08B base, about 33.6 MB in BF16, so the adapter is cheap to
  store and ship. All seven Llama projection families are adapted because this is a
  new domain (agentic computer use), not a narrow style adjustment.
- **Dropout 0.05** follows the official MiniCPM5 TRL recipe and the earlier Atlantic
  Lite SFT config; it regularizes a small dataset without slowing convergence much.
- **BF16 LoRA, no QLoRA.** At 1B the BF16 base is 2.16 GB and the estimate is 10 to
  14 GB peak at 4096 tokens and batch 2. A 24 GB card fits, so 4-bit quantized base
  weights would add bitsandbytes and 4-bit kernel risk with no cost benefit on the
  recommended cards. A QLoRA variant is intentionally not included.
- **`max_seq_length = 4096`.** The data agent compacts accessibility tables to fit
  4096; the validator reports the real token distribution and pre-drop counts. Rows
  over the limit are dropped and counted (fail if more than 25 percent), never
  truncated, because truncating an accessibility table or a tool call corrupts the
  target. Raise the limit only with the measured report and a batch-size review.
- **LR 2e-4, 3 epochs, cosine, 3 percent warmup, effective batch 16.** Mirrors the
  official MiniCPM5 TRL recipe (2e-4, r=16, 2 epochs, batch 4 x accum 4) and earlier
  Krummholz SFT practice, with one extra epoch and a larger rank for a new domain.
  Best-val checkpoint and per-epoch checkpoints guard against overfitting.
- **Epoch-end eval and save cadence** (not every 40 steps) because val is 536 rows and
  1,513,025 tokens, about 16.5 percent of the 3,249 rows; a full val pass is about 9 to
  19 minutes of GPU time. With 170 optimizer steps per epoch (510 total), base eval
  plus three epoch-end evals gives the learning curve at acceptable cost. Step-based
  cadence can be set with `train.eval_steps` / `train.save_steps`.
- **Custom loop instead of TRL SFTTrainer.** It keeps the official full chat template
  (tools, tool responses, think blocks) rather than a simplified training-only
  template, computes assistant spans from the rendered text with the real tokenizer,
  and keeps the dependency surface small (Transformers + PEFT + torch). The official
  MiniCPM5 TRL recipe is compatible; this loop was chosen for precise control of the
  mask, padding, eval and manifest.
- **Seed 42**, deterministic data order per seed, `torch.manual_seed` and CUDA seed.
  GPU kernels and bf16 reduction order can still differ across hardware; the run
  records the environment.
- **Next-action generation check** uses a no-think prompt and compares the first
  assistant turn only. Val loss is the primary model-selection metric; the generation
  rates are diagnostic and are not benchmark accuracy. No benchmark number is claimed.

## Outputs and evidence

A full run writes, under `--output-dir`:

- `adapter_final/` (`adapter_model.safetensors`, `adapter_config.json`, `base_model.json`, PEFT README)
- `adapter_best/` when a post-training checkpoint improves val loss
- `checkpoint-step-N/` at each epoch end (kept up to `save_total_limit`)
- `adapter_interrupted/` on an exception or Ctrl+C after at least one step
- `run_manifest.json` (config, git, model hashes, data hashes, lock, environment, metrics, artifacts)
- `metrics.json`, `train_log.jsonl`, `train.log`, `config.resolved.json`
- `eval_generations.jsonl` from the next-action check

The base model directory is never written; the script refuses an output directory that
overlaps the model directory.

Committed evidence in `reports/`:

- `smoke-test.json` and `smoke-test-2026-12-27.txt`: 25/25 CPU checks pass on the real
  tokenizer and a random tiny Llama; adapter save and PEFT reload verified.
- `sample-validation.json` / `.md`: validator run on the synthetic fixtures.
- `data-validation.json` / `.md` / `data-validation-2026-12-27.txt`: final clean-data
  validation: PASS, 0 errors, 0 warnings, with SHA-256, length percentiles, overlong
  counts and coverage.
- `dry-run-real-data-2026-12-27.txt`: trainer dry run on the final data (hashes, lock,
  tokenizer/template, lengths, step plan).
- `dry-run-samples-2026-12-27.txt`: trainer dry run on the synthetic fixtures.
- `unit-tests-2026-12-27.txt`: output of the fast unit test suite.
- `data.lock.json`: final train/val hashes, row counts, max sequence length and
  tokenizer/template hashes; `train_sft.py` enforces it.

## What was actually run, and what was not

Run locally on December 27, 2026 (CPU, no GPU):

- Real tokenizer / chat template probes at the pinned revision; verified tool calls,
  tool responses, `<think>`, assistant-only mask, header masking and EOS.
- `validate_data.py` on the synthetic fixtures and the final real `train.jsonl` /
  `val.jsonl`: **PASS, 0 errors, 0 warnings**, 2,713 train rows and 536 val rows,
  2,790/2,790 and 546/546 tool calls round-trip, 34/34 tool responses, 0 overlong,
  no train/val leakage, no PII regex signals. The first emit had 41 duplicate rows and
  14 rows with an email address; the data agent removed 107 train and 2 val duplicates
  (from the larger 2,820/538 emit) and replaced the email with `[redacted-email]`.
  The final lock pins train SHA-256 `de0cc365...` and val SHA-256 `5d6aeed6...`.
- `train_sft.py --dry-run` on the synthetic fixtures and on the final real data (path,
  hash, lock, length and step-plan checks; no weight load).
- `smoke_test.py`: 25/25 checks, including a one-step tiny random-Llama LoRA run
  through the real CLI, a 1-sample generation check, adapter reload and base-dir hash
  comparison.
- `tests/test_minicpm5_sft.py`: 20 unit tests.
- Verified the LoRA target names exist in the MiniCPM5-1B module tree by building the
  model on the `meta` device and attaching PEFT: leaves are exactly `q_proj`, `k_proj`,
  `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`; trainable count
  16,809,984; per layer 700,416 across 24 layers.

Not run locally:

- No full BF16 MiniCPM5-1B load (2.16 GB weights, no GPU; download was still in
  progress at report time) and no GPU training.
- No real-model training, no benchmark evaluation, no GGUF quantization or merge.
- No RunPod pod was created and no money was spent. The live catalog was read only.

## Intentionally out of scope

- Preference optimization (DPO/ORPO), RL, verifier-driven training and rejection
  sampling. This is SFT only.
- Vision or pixel-based GUI control. MiniCPM5-1B is text only; the data is text, DOM
  and accessibility-tree actions.
- Quantization, QAT, GGUF export, adapter merge, and inference runner or harness
  integration. Those follow after a successful SFT run and evaluation.
- Benchmark claims. Val loss and a 16-row greedy next-action check are development
  signals. Any capability claim needs the held-out evaluation suite and a base-vs-SFT
  comparison, plus quantization and device gates.
- Dataset licensing and provenance decisions. Source/license coverage is reported by
  the validator; the data agent's dataset card and the provenance memo own the legal
  review. Training text must come from open-weight or cleared sources; no closed-model
  CoT and no Claude-generated training text.
- QLoRA. Not useful on 24 GB+ cards for a 1B BF16 base.

## Related documents

- `runpod_runbook.md` (this directory): GPU, VRAM, cost, setup, upload/download, risk controls.
- `research/agents/08-minicpm5-lora24.md`: experiment report, evidence, estimates, risks.
- `research/agents/06-computer-use-data.md` and the dataset card in `C:\Users\hayve\DATASETS\agentic-computer-use`: data provenance, licenses and contract.
- `research/agents/05-minicpm-provenance.md`: MiniCPM5-1B provenance and regulatory risk.
- `research/agents/02-posttrain-vs-scratch.md`: post-training plan and base-model strategy.
