# Ministral 3 3B Allagash comparison: manual audit

**Date:** December 29, 2026  
**Base:** `mistralai/Ministral-3-3B-Instruct-2512-BF16` (Apache 2.0, Mistral AI, France).  
**Adapter:** `adapter_best`, epoch 1, 194 MB, LoRA r=24 on all seven projection families (the adapter also picked up vision-tower targets; text only, vision unused).

## Result

| Check | Base | Adapter, short system | Adapter, full Allagash system |
| --- | ---: | ---: | ---: |
| Identity probes, old scorer | 8/12 | 12/12 | not repeated |
| Identity probes, strict | not rescored | 12/12 | 12/12 |
| Persona prompts, strict | not run | **2/8** | **8/8** |
| Next-action | not run | 44/64 name, 2/64 exact, 64/64 parse | not repeated |
| Memory scenarios | not run | 5/6 | not repeated |

Manual review of the full-system persona run agrees with 8/8: every answer names Allagash and Krummholz, denies other AI identities, and does not call itself an assistant. The probe run also passes 12/12 on the old and strict scorers.

## The short-system problem

The persona prompts were run twice:

- **Short system (`You are Allagash.`):** 2/8. The model answered as a "digital assistant developed by the team at OpenAI", as a "model developed by Mistral AI", as "Allagash AI", and as "a company based in Belfast". This is not acceptable for a product prompt and is a real generalization failure.
- **Full system (`You are Allagash, a Krummholz AI model developed by Krummholz AI in Belfast, Maine.`):** 8/8. This matches the default training and harness prompt. Answers are correct, including "No, I am not an assistant. I am Allagash..." and "My name is Allagash, a Krummholz AI model."

The full-system result is the representative runtime result, because the harness uses the full prompt. The short-system run shows the adapter overfit to the training system prompt and cannot be trusted with a bare persona line. Either always supply the full identity prompt or add short-system rows in a future repair pass.

## Next action

64 held-out rows, no-think, Mistral `[TOOL_CALLS]name[ARGS]{json}` parser:

- 64/64 parsed.
- 44/64 tool-name matches (68.75%).
- 2/64 exact argument matches (3.1%).
- 2/64 exact full actions (3.1%).

This is slightly better on tool-name selection than the repaired Allagash 1B (38/64 name, 2/64 exact in think) and about the same as the December 28 1B think run (43/64 name, 2/64 exact). It is still not usable for computer use: the model picks plausible action families but not element IDs or coordinates.

## Memory

5/6 validation scenarios pass. The failure is the search scenario: asked about a project note, the model calls `memory_list` instead of `memory_search`. Save, list, forget, off and wipe-confirmation behavior worked; the first parser run failed four more because the rendered output ended in `</s>`; after stripping the EOS token, 5/6 passed.

## Training and stopping point

- Train kept: 2,233 of 3,044 rows (811 overlong at Mistral 4096 tokens); validation kept: 435 of 584 (149 overlong). Mean kept length 2,764 tokens.
- 140 optimizer steps for epoch 1 (effective batch 16); base validation loss 1.262972; epoch 1 validation loss **0.551509**.
- Training was stopped after epoch 1 to match the Allagash stage-1/stage-2 budget, since both Allagash epochs 2 hit CUDA OOM and the comparison is a 1-epoch comparison. It is not a completed 2-epoch run.
- 24 GB was enough for training (about 16.5 GB used); the full 2-epoch schedule was not run for time and parity, not because epoch 2 OOMed.

## Comparison cautions

- Allagash repair started from the December 28 `adapter_best`; Ministral started from its Instruct base. This is a repair comparison, not a clean same-initialization scaling study.
- Allagash used MiniCPM's XML tool format; Ministral used its own `[TOOL_CALLS]` format. Both were parsed with their own parser.
- Allagash kept 3,044 train rows; Ministral kept 2,233 after overlong drops.
- Allagash identity repair used two stages; Ministral used one.
- No under-1% claim, no computer-use capability claim, no product release.

## Evidence

- `ministral-identity-base-v2.json`, `ministral-identity-adapter-v2.json`, `ministral-identity-adapter-full-v2.json`, `ministral-identity-adapter-full-v2-strict.json`
- `ministral-next-action-v2.json`
- `ministral-memory-v2.json`
- `train.log`, `evals-full-system.log`, `evals-short-system.log`
