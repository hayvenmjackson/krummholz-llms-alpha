# Allagash comparison on Ministral 3 3B Instruct 2512

**Run date:** December 29, 2026 (Eastern)  
**Base:** `mistralai/Ministral-3-3B-Instruct-2512-BF16` (Apache 2.0, Mistral AI, France).  
**Purpose:** run the same combined identity-repair, computer-use and memory-tool data on a second, larger Apache 2.0 model. It carries the Allagash name for the comparison; it is not a product release.

## Why this base

- Apache 2.0, no revenue cap, no per-user restriction, 256K context (Mistral documentation), 3B language model and about 1.9 GB at Q4.
- Western but not US. OLMo 3 7B and Gemma 4 E2B remain the US Apache options in `docs/ALLAGASH_NEXT_BASE_2026-12-29.md`.
- Instruct BF16, not FP8, so LoRA training and adapter evaluation stay in BF16.

## Training design

- Same train/val JSONL as Allagash v2: 2,713 computer-use, 300 Allagash-first identity-v5 and 31 memory-tool rows; validation 536 / 42 / 6. Every row carries an explicit Allagash system prompt, so the Mistral chat template does not inject its own default "You are Ministral..." prompt.
- LoRA r=24, alpha=48, dropout 0.05, all seven projection families; 2 epochs, batch 1 x accumulation 16, LR 1e-4 cosine, 3% warmup, seed 42, max sequence 4096.
- Text-only: the vision tower is not used. The Mistral own chat template renders tools and `[TOOL_CALLS]`; assistant-token masks supervise assistant turns.
- The 4096 limit drops rows whose Mistral-rendered form is longer; 2,258 of 3,044 train rows and a smaller validation subset are kept. This is recorded in `metrics.json`.

## Files

| File | Purpose |
| --- | --- |
| `config.json` | Ministral LoRA config |
| `train_sft.py` | BF16 LoRA trainer with Mistral template + assistant masks |
| `eval_identity.py` | Held-out identity probes and Allagash persona prompts |
| `eval_next_action.py` | Held-out next-action check, parsing `[TOOL_CALLS]name[ARGS]{json}` |
| `run_pod.sh` | Dry run, training and evaluation export |
| `run_evals.sh` | Identity base/adapter, strict rescore, next-action, memory |

Evaluation uses `training/allagash-v2/score_identity_strict.py` and `training/allagash-v2/eval_memory.py` for the shared strict and memory checks.

## Not in scope

No decensor, no vision training, no DPO/RL, no quantization or product release, no under-1% or computer-use capability claim.
