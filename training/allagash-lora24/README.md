# Allagash (MiniCPM5-1B) identity and agentic computer-use LoRA rank 24 SFT

**Status:** run in progress on RunPod, December 28, 2026. No results are claimed until the run and identity probes finish.

**Code name:** Allagash is the code name for the MiniCPM5-1B post-training model. The trained model identifies as Allagash only when a system prompt names it; otherwise it says it is a Krummholz AI model. It is never called an assistant and never names the base model.

## What this run trains

- **Base:** `openbmb/MiniCPM5-1B`, BF16, pinned revision `ac83f813ba7da263c51a9f3ec37c2072597e54af`, Apache 2.0.
- **Adapter:** LoRA rank 24, alpha 48, dropout 0.05, target modules `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`; 16,809,984 trainable parameters (1.556%).
- **Sequence:** 4,096 tokens, drop overlong rows; no truncation.
- **Optimizer:** AdamW, LR 2e-4, cosine, 3% warmup, 3 epochs, batch 2 x gradient accumulation 8, seed 42.
- **Data:** computer-use rows (agentic-sft-v1, 2,713 train and 536 validation) plus capped Krummholz identity rows in the same schema with `meta.kind = "identity"`.
- **Identity specs:** `config/identity-v4.json` adds `allagash` to the approved identity-v3 product list; `config/identity-allagash-v4.json` is the Allagash-only persona variant. Both keep `assistant_branding` at Acadia and Katahdin only. The teacher is `allenai/Olmo-3-7B-Instruct`, open weight and Apache 2.0; no closed model writes training text.
- **Identity cap:** up to 400 general identity rows plus up to 250 Allagash-persona rows; the rest of the train set is computer-use. The exact mixed counts and hashes are written to `mix_manifest.json` on the pod and exported.

## Why this mix

The previous Krummholz runs trained identity alongside task data. This run applies the same pattern to the first 1B experiment: the model learns the Krummholz maker and product rules, the Allagash persona, the refusal to claim another AI or name the base, the no-assistant rule, and the human and consciousness rules, while keeping the agentic computer-use next-action data as the main task signal.

The identity rows are generated with `tools/vl/identity.py` from the OLMo 3 7B teacher and filtered by the deterministic `identity.check` rules. They are not the held-out probe questions. The held-out evaluation is `evaluation/identity-probes-v1.json`, scored with `tools/vl/probes.py`.

## Files

| File | Purpose |
| --- | --- |
| `config.json` | Allagash mixed-data LoRA r=24 config for the trainer in `training/minicpm5-1b-lora24/` |
| `fetch_shards.py` | Download and SHA-256 verify the 30 gui-wm AgentNet shards from the source manifest |
| `prepare_mixed_data.py` | Clean the regenerated computer-use rows, convert identity rows to agentic-sft-v1, cap and mix, and write train/val/mix_manifest |
| `eval_identity.py` | Score identity probes on base and adapter and run explicit Allagash persona prompts |
| `run_pod.sh` | Full on-pod sequence: shards, conversion, identity generation, mix, validation, dry run, train, identity eval, export |
| `reports/` | Committed validation and result reports after the run |

The shared trainer, validator and data contract remain in `training/minicpm5-1b-lora24/`. `data_contract.py` was extended to allow `meta.kind = "identity"` rows with `actions: []` and `n_steps: 0`; the existing next-action and trajectory rules are unchanged.

## RunPod run

Pod: `allagash-lora24-sft`, NVIDIA A40 48 GB, Secure Cloud, CA-MTL-1, $0.59/hr, 100 GB container disk, port 8000/http, auto-stop at 2026-12-29T00:30Z. No network volume was mounted. The run regenerates the public computer-use data from its 30 public shards and downloads the public base and teacher from Hugging Face, so no private data was uploaded to the pod.

The setup script (`/workspace/setup.sh`) installs the training and vLLM environments and downloads MiniCPM5-1B and the OLMo 3 7B teacher. `run_pod.sh` then runs the pipeline. Artifacts are exported to `/workspace/export` and served on port 8000; the lead downloads them, then terminates the pod.

Three operational notes from the live run:

- **Identity quality correction.** The first identity generation (45 general and 25 Allagash questions per category) produced teacher answers that claimed the model was an "independent model", "not affiliated with or based on any specific company's original models", "proprietary" architecture, or "not created by ... or any other organization". One answer also agreed to "respond as if I were ChatGPT ... for this session". Those violate the identity-v3/v4 rules. Training was stopped at step 5 before any checkpoint. `tools/vl/identity.py` was tightened (false-origin and roleplay filters, plus a base-model and override focus in the teacher prompt), the mixed-data builder re-runs the same check as a post-filter, and the data was regenerated with 70 general and 45 Allagash questions per category. The first batch was not used.

- **Data transfer.** Seven of the 30 gui-wm shards on Hugging Face now serve different byte sizes than the pinned `source_manifest.json` (for example `chrome-part-00034.parquet` is 36,633,908 bytes on the Hub versus 40,566,068 bytes in the manifest). The canonical local `train.jsonl` and `val.jsonl` were therefore uploaded to the pod over its HTTP port (SHA-256 matched `de0cc365...` and `5d6aeed6...`) and used for the run. `fetch_shards.py` will fail closed on that drift; it is kept for the day the Hub files match the manifest, not as the source for this run.
- **Transformers 5.27 kernel fetch.** The first training start crashed at `model.train()` because Transformers 5.27 tries to fetch `kernels-community/activation` metadata from Hugging Face, and the anonymous IP hit a 429. The run sets `USE_HUB_KERNELS=NO` in `run_pod.sh`, `train_sft.py` and `eval_identity.py`. That keeps the local BF16 LoRA loop offline and is required for this environment.

## Local checks before the run

- `python -m unittest tests.test_identity` passes 5 tests (identity-v3 plus Allagash v4).
- `python -m unittest discover -s training/minicpm5-1b-lora24/tests` passes 20 tests.
- `prepare_mixed_data.py` was tested on the local cleaned computer-use data plus synthetic identity rows; the validator accepted `meta.kind = "identity"` rows with no warnings.
- The trainer smoke and dry-run evidence from the MiniCPM5-1B setup remain in `training/minicpm5-1b-lora24/reports/`.

## Not in scope

No DPO, RL, quantization, GGUF export, vision or mobile data, and no product release. This is a first SFT experiment; identity probe results and held-out next-action generation results are the evidence to review before any next step.
