# Allagash comparison base: Ministral 3 3B

**Date:** December 29, 2026  
**Decision:** use **Ministral 3 3B** (Mistral AI, France) for the next Allagash comparison run. Apache 2.0, 256K context, 3B parameters, about 1.9 GB at Q4.  
**Related:** `docs/US_ALTERNATIVE_2026-12-29.md` for the original shortlist; `docs/LICENSE_COMPARISON_2026-12-29.md` for Apache 2.0 versus the NVIDIA model license.

## Why Ministral 3 3B

- **License:** Apache 2.0. No revenue threshold, no custom model license, no vendor attribution/NOTICE condition beyond Apache's normal notices.
- **Context:** 256K, far above the 4,096-token training length and enough for long memory and computer-use contexts.
- **Size:** 3B parameters, about 1.9 GB at Q4. Larger than the 1.08B MiniCPM5-1B, but far smaller than a 7B and well within the "compromise on file size" allowance.
- **Origin:** France, Western but not US. If a US-only base is required later, OLMo 3 7B and Gemma 4 E2B remain the Apache 2.0 US options.
- **No revenue cap:** unlike LFM3-1.7B, which is technically attractive but uses the LFM Open License with a $10M annual revenue threshold.

## What changed from the December 28 shortlist

- LFM3-1.7B is dropped for this comparison because its custom license has a revenue cap. It remains a good technical fit if the company is confident it stays under $10M and accepts the license risk.
- OLMo 3 7B remains the fully open US fallback. It has 65,536 context and Apache 2.0; no context extension is needed. It is 4.5 GB at Q4 and slower to train.
- Gemma 4 E2B remains the smaller US Apache 2.0 option at 128K and about 2.9 to 3.2 GB Q4.
- NVIDIA Nemotron 3 Nano 4B is excluded from the Apache comparison because it uses the NVIDIA Open Model License, not Apache 2.0.

## Planned comparison

The same combined pass is planned on Allagash and Ministral 3 3B:

- identity repair with the Allagash identity contract;
- heavier computer-use training with more full trajectories and a lower identity share;
- no decensor training;
- an early-stopping run (1 or 2 epochs) and the same held-out next-action evaluation.

The identity repair and memory protocol are base-agnostic. Ministral carries the Allagash name for the comparison run; the model protocol and memory file stay identical.

## Open decisions before the run

1. Confirm the data expansion for "heavier computer use" (more gui-wm trajectories and apps).
2. Confirm the identity-repair method and the strict identity verifier.
3. Freeze the memory protocol before deciding whether memory SFT rides the same run or follows it.

## Sources

- Ministral 3 3B model documentation: https://docs.mistral.ai/models/ministral-3-3b-25-12.md
- LFM3-1.7B: https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF
- LFM license: https://docs.liquid.ai/lfm/help/model-license.md
- OLMo 3 7B: https://huggingface.co/allenai/Olmo-3-1025-7B
- Gemma 4 model card: https://gemma.ai/models/gemma-4/model-card.md
- NVIDIA Nemotron Open Model License: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/
