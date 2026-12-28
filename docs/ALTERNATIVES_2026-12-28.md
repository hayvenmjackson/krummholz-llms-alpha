# Non-OLMo Western small-model alternatives, December 28, 2026

**Prepared while the Allagash A40 pod was starting.** This is a brief search, not a full bake-off. Sizes are from the public model cards and GGUF repositories on December 28, 2026. Only Q4 file sizes are compared; no inference benchmark was run.

## Bottom line

None of the three vendors named produces a direct rival to MiniCPM5-1B at 1.08B parameters, 131K context and a 0.69 GB Q4 file.

- **Thinking Machines:** the smallest open-weight models are **Inkling 2 Mini** (26.4B total, 5.4B active, 1M context, Apache 2.0, released November 20, 2026) and **Inkling-Small** (276B total, 12B active, 1M context, Apache 2.0, released July 30, 2026). Neither is an on-device model. Tinker is a fine-tuning API, not a sub-1B open-weight model.
- **Meta:** **Llama 3.2 1B** is the only big-vendor model that fits a strict sub-1GB budget with a 128K context. Q4_K_M is 807.7 MB. It is older (September 2024), weaker than MiniCPM5-1B, and under the custom Llama 3.2 Community License, not Apache 2.0.
- **Google:** **Gemma 3 1B** is only 32K context. **Gemma 4 E2B** (2B effective, 128K, Apache 2.0, released April 2026) is the interesting Google model, but its static Q4_0 weights are 2.9 GB and BF16 is 11.4 GB, so it is not a sub-1GB option. **Gemma 3 4B** is 128K but around 2.5 GB at Q4 and under Gemma Terms.
- **The closest non-OLMo Western fit is Liquid AI, not one of those three.** **LFM3-1.7B** (US, 1.7B, 256K context, native tool calling, LFM Open License v1.0) has a QAD-Q4_0 file of 1,049.6 MB and a Q4_K_M file of 1,099.6 MB. It is just over a decimal GB, but under 1 GiB at QAD-Q4_0. Its license has a $10 million annual revenue threshold, so it is not Apache 2.0.
- **For a strict sub-1GB long-context model**, **LFM2.5-1.2B** (US, 1.2B, 128K, Q4_K_M 731 MB) is the best technical fit, with the same $10M revenue threshold. **Llama 3.2 1B** is the fallback if a custom but well-known license and weaker capability are acceptable.

## Comparison

| Model | Origin | License | Params | Context | Q4 size | Fit for Krummholz |
| --- | --- | --- | ---: | ---: | ---: | --- |
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) | Liquid AI, US | LFM Open License v1.0 ($10M annual revenue threshold) | 1.7B | 256K | QAD-Q4_0 1,049.6 MB; Q4_K_M 1,099.6 MB | **Best near-1GB upgrade.** Native tool calling, long context, US vendor. Over a decimal GB by about 5%; under 1 GiB at QAD-Q4_0. License threshold must be accepted. |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) | Liquid AI, US | LFM Open License v1.0 ($10M threshold) | 1.2B | 128K | Q4_K_M 731 MB | **Best strict sub-1GB long-context fit.** Older than LFM3; same license threshold. License and README were saved locally on December 27; the GGUF download stalled and is not present. |
| [Llama 3.2 1B Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | Meta, US | Llama 3.2 Community License | 1.23B | 128K | Q4_K_M 807.7 MB | Only big-vendor strict sub-1GB long-context model. Older and weaker; custom license with acceptable-use, naming and 700M MAU terms. |
| [Gemma 4 E2B](https://gemma.ai/models/gemma-4/model-card.md) | Google DeepMind, US | Apache 2.0 | 2B effective | 128K | Q4_0 static 2.9 GB; BF16 11.4 GB | Strongest Apache 2.0 Google option with 128K and native function calling, but about 3 GB at Q4. Not sub-1GB. |
| [Gemma 3 1B](https://gemma.ai/models/gemma-3/) | Google DeepMind, US | Gemma Terms of Use | 1B | 32K | about 0.8 GB | Fits size, but only 32K context and Gemma terms. |
| [Gemma 3 4B](https://gemma.ai/models/gemma-3/) | Google DeepMind, US | Gemma Terms of Use | 4B | 128K | about 2.5 GB | Good 128K quality but over 1GB and Gemma terms. |
| [Llama 3.2 3B](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | Meta, US | Llama 3.2 Community License | 3.21B | 128K | about 2.0 GB | Stronger than 1B; over 1GB; custom license. |
| [Ministral 3 3B](https://docs.mistral.ai/models/ministral-3-3b-25-12.md) | Mistral AI, France | Apache 2.0 | 3B | 256K | about 1.9 GB | Best Apache 2.0 long-context option if 2GB is acceptable. Released December 2025. |
| [Granite 4.1 3B](https://huggingface.co/ibm-granite/granite-4.1-3b) | IBM, US | Apache 2.0 | 3B | 131K | about 2.1 GB | Apache 2.0 US option; over 1GB; strong tool use. |
| [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | Hugging Face, US/France | Apache 2.0 | 3B | 64K native; 128K with YaRN | about 2 GB | Apache 2.0, but over 1GB and only 64K native. |
| [Inkling 2 Mini](https://thinkingmachines.ai/model-card/inkling-2-mini/) | Thinking Machines Lab, US | Apache 2.0 | 26.4B total, 5.4B active | 1M | far over 1GB | Not on-device; 1M context; Apache 2.0. |
| [Inkling-Small](https://thinkingmachines.ai/model-card/inkling-small/) | Thinking Machines Lab, US | Apache 2.0 | 276B total, 12B active | 1M | far over 1GB | Data-center model; not a small model. |

## Recommendation

1. **If the 1GB cap can flex by about 5%:** test **LFM3-1.7B**. It is the best Western fit for the direction of the project: US vendor, 256K context, native tool calling, 1.7B, and about 1.05GB at QAD-Q4_0. The main downsides are the LFM Open License v1.0 $10M revenue threshold and the fact that it is not Apache 2.0. Confirm the license with counsel before making it a product base.
2. **If the cap is strict:** **LFM2.5-1.2B** is the best technical fit at 731MB with 128K. **Llama 3.2 1B** is the fallback if you want a big-vendor name and 808MB; expect weaker coding, math and tool use, and read the Llama 3.2 Community License carefully.
3. **If the cap can move to about 2 to 3GB:** **Gemma 4 E2B** is the strongest Apache 2.0 Google option with 128K and tools. **Ministral 3 3B** is the Apache 2.0 long-context alternative at 256K. Both are far above the current 1GB target.
4. **Do not pick Thinking Machines for this slot.** Its smallest open model is 26.4B total, 5.4B active; it is a 1M-context data-center model, not an on-device base.

For the next experiment after Allagash, I would order: **LFM3-1.7B** (if 1.05GB is acceptable), **LFM2.5-1.2B** (strict cap), **Llama 3.2 1B** (strict cap, big-vendor fallback), **Gemma 4 E2B** (Apache 2.0, 3GB). This is a sourcing recommendation, not a benchmark result.

## Sources

- Thinking Machines Inkling 2 Mini: https://thinkingmachines.ai/model-card/inkling-2-mini/
- Thinking Machines Inkling-Small: https://thinkingmachines.ai/model-card/inkling-small/
- Artificial Analysis on Inkling 2 Mini: https://artificialanalysis.ai/pt/articles/inkling-2-mini
- LFM3-1.7B docs: https://docs.liquid.ai/lfm/models/lfm3-1.7b.md
- LFM3-1.7B GGUF: https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF
- LFM2.5-1.2B: https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct
- LFM Open License v1.0: https://docs.liquid.ai/lfm/help/model-license.md
- Llama 3.2 model card: https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md
- Llama 3.2 1B Q4_K_M: https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF
- Gemma 4 model card: https://gemma.ai/models/gemma-4/model-card.md
- Gemma 3 model card: https://gemma.ai/models/gemma-3/
- Ministral 3 3B: https://docs.mistral.ai/models/ministral-3-3b-25-12.md
- Granite 4.1 3B: https://huggingface.co/ibm-granite/granite-4.1-3b
- SmolLM3-3B: https://huggingface.co/HuggingFaceTB/SmolLM3-3B
