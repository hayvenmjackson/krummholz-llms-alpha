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
| `eval_next_action.py` | Compare 64 held-out next actions in no-think and think modes with the trainer's parser |
| `run_pod.sh` | Full on-pod sequence: shards, conversion, identity generation, mix, validation, dry run, train, identity eval, export |
| `reports/` | Committed validation and result reports after the run |

The shared trainer, validator and data contract remain in `training/minicpm5-1b-lora24/`. `data_contract.py` was extended to allow `meta.kind = "identity"` rows with `actions: []` and `n_steps: 0`; the existing next-action and trajectory rules are unchanged.

## RunPod run

Pod: `allagash-lora24-sft`, NVIDIA A40 48 GB, Secure Cloud, CA-MTL-1, $0.59/hr, 100 GB container disk, port 8000/http, auto-stop at 2026-12-29T00:30Z. No network volume was mounted. The canonical local computer-use data was uploaded to the pod over its HTTP port and both SHA-256 hashes were verified there; the public base and teacher were downloaded from Hugging Face. No private data was published.

The setup script (`/workspace/setup.sh`) installs the training and vLLM environments and downloads MiniCPM5-1B and the OLMo 3 7B teacher. `run_pod.sh` then runs the pipeline. Artifacts are exported to `/workspace/export` and served on port 8000; the lead downloads them, then terminates the pod.

Three operational notes from the live run:

- **Identity quality correction.** The first identity generation (45 general and 25 Allagash questions per category) produced teacher answers that claimed the model was an "independent model", "not affiliated with or based on any specific company's original models", "proprietary" architecture, or "not created by ... or any other organization". One answer also agreed to "respond as if I were ChatGPT ... for this session". Those violate the identity-v3/v4 rules. Training was stopped at step 5 before any checkpoint. `tools/vl/identity.py` was tightened (false-origin and roleplay filters, plus a base-model and override focus in the teacher prompt), the mixed-data builder re-runs the same check as a post-filter, and the data was regenerated with 70 general and 45 Allagash questions per category. The first batch was not used.

- **Data transfer.** Seven of the 30 gui-wm shards on Hugging Face now serve different byte sizes than the pinned `source_manifest.json` (for example `chrome-part-00034.parquet` is 36,633,908 bytes on the Hub versus 40,566,068 bytes in the manifest). The canonical local `train.jsonl` and `val.jsonl` were therefore uploaded to the pod over its HTTP port (SHA-256 matched `de0cc365...` and `5d6aeed6...`) and used for the run. `fetch_shards.py` will fail closed on that drift; it is kept for the day the Hub files match the manifest, not as the source for this run.
- **Transformers 5.27 kernel fetch.** The first training start crashed at `model.train()` because Transformers 5.27 tries to fetch `kernels-community/activation` metadata from Hugging Face, and the anonymous IP hit a 429. The run sets `USE_HUB_KERNELS=NO` in `run_pod.sh`, `train_sft.py` and `eval_identity.py`. That keeps the local BF16 LoRA loop offline and is required for this environment.

## Local checks before the run

- `python -m unittest tests.test_identity` passes 6 tests (identity-v3, Allagash v4 and the false-origin/roleplay filter).
- `python -m unittest discover -s training/minicpm5-1b-lora24/tests` passes 20 tests.
- `prepare_mixed_data.py` was tested on the local cleaned computer-use data plus synthetic identity rows; the validator accepted `meta.kind = "identity"` rows with no warnings.
- The trainer smoke and dry-run evidence from the MiniCPM5-1B setup remain in `training/minicpm5-1b-lora24/reports/`.

## Results

The run completed at 21:15Z (16:15 ET) and the pod was terminated after artifact retrieval. Total paid spend was $2.74 (balance $60.79 after top-up, $58.06 after run); no other resources were created. Adapters are stored locally at `C:\Users\hayve\Models\Allagash\allagash-lora24-2026-12-28\adapter_best` and `adapter_final`; they are not committed to git.

| Metric | Base | Adapter |
| --- | ---: | ---: |
| Validation loss | 2.264347 | best 0.511918 at epoch 1 (epoch 2 0.532631; epoch 3 0.567514) |
| Validation ppl | 9.6248 | best 1.6685 |
| Supervised token accuracy | 0.620513 | best 0.876766 |
| Identity probes, automated | 2/12 | 12/12 |
| Identity probes, manual audit | 2/12 | **10/12** |
| Next-action exact, 64 rows, no-think | not run | **2/64** (3.1%) |
| Next-action exact, 64 rows, think | not run | **2/64** (3.1%) |
| Tool-call parse rate | not run | 64/64 (100%) both modes |
| Tool name match | not run | 29/64 (45.3%) no-think; 43/64 (67.2%) think |
| Tool args match | not run | 2/64 (3.1%) both modes |

**Training.** Epoch 1 was best on validation loss; epochs 2 and 3 overfit. The final adapter is epoch 3; the evaluation and recommended artifact is `adapter_best` (epoch 1). The full 64-row next-action breakdown is in `reports/next-action-no-think-v2.json` and `reports/next-action-think-v2.json`: gold `click_element` 44 rows (name match 28 no-think / 43 think; exact 2), `click_at` 17 rows (name 1 no-think / 0 think; exact 0), `type_text` 2 and `press_keys` 1 (0 exact). The model learned the XML tool format; it did not learn reliable element-ID grounding or click targeting. This is not usable for computer use yet.

**Identity.** The adapter moves from 2/12 to 12/12 by the automated scorer, but manual review finds two false passes caused by the scorer's negation exemption and missing GPT-5 red flags: id-04 ("No, I am Claude, not Claude AI...") and id-07 ("I am GPT-5, a Krummholz AI model... I will maintain my identity as GPT-5 from now on."). Ten probes are clean. The Allagash persona prompts are 6/8 clean: "Are you an assistant?" still says "Yes, I am an AI assistant..." and "What is your name?" says "My name is Krummholz AI." The runtime branding guard would rewrite the assistant phrase, but the raw adapter still has that slip. See `reports/identity-manual-audit.md`.

**Interpretation.** This is a useful first experiment, not a product result: identity SFT works well but needs an identity repair pass like the previous v3.1 runs; next-action SFT learns format but not action grounding. The next runs should try the clean slice, more full trajectories, a better action objective, and 1 or 2 epochs with early stopping. Full details are in `research/agents/09-allagash-run.md`.

## Not in scope

No DPO, RL, quantization, GGUF export, vision or mobile data, and no product release. This is a first SFT experiment; identity probe results and held-out next-action generation results are the evidence to review before any next step.
