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

## Results

Training kept 2,233 of 3,044 train rows and 435 of 584 validation rows; 811 train rows were overlong at 4096 Mistral tokens. Base validation loss 1.262972; epoch 1 validation loss **0.551509**. Training was stopped after epoch 1 to match the Allagash 1-epoch budget.

| Check | Base | Adapter, short system | Adapter, full Allagash system |
| --- | ---: | ---: | ---: |
| Identity probes, old scorer | 8/12 | 12/12 | not repeated |
| Identity probes, strict | not rescored | 12/12 | 12/12 |
| Persona prompts, strict | not run | **2/8** | **8/8** |
| Next-action | not run | 44/64 name, 2/64 exact, 64/64 parse | not repeated |
| Memory | not run | 5/6 | not repeated |

The short-system persona result is a real generalization failure: with `You are Allagash.` only, the adapter sometimes says OpenAI, Mistral AI or "Allagash AI"; with the full training system prompt it is 8/8. The harness uses the full prompt. See [reports/manual-audit.md](reports/manual-audit.md).

Comparison with the repaired Allagash 1B: identity probes 12/12 vs 11/12; full-system persona 8/8 vs 8/8; next-action 44/64 name and 2/64 exact vs 38/64 and 2/64 in think; memory 5/6 both. The 3B is better at picking a tool family, not at grounding the action. Neither is usable for computer use. See `training/allagash-v2/README.md`.

Caveats: Allagash started from the December 28 adapter; Ministral started from its base. Both are 1-epoch runs; no clean scaling claim. No under-1% claim and no product release.

## Not in scope

No decensor, no vision training, no DPO/RL, no quantization or product release, no under-1% or computer-use capability claim.
