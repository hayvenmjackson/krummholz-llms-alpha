# MiniCPM5-1B provenance, regulatory risk and non-Chinese alternatives

**Prepared for:** Hayven Jackson, Krummholz AI LLC  
**Date:** December 27, 2026  
**Scope:** provenance and risk assessment for the first SFT base, with a comparison of non-Chinese open-weight alternatives and questions for counsel. This is not legal advice.

## Bottom line

MiniCPM5-1B is a Chinese-origin model. It was released on May 25-26, 2026 by ModelBest (Mianbi Zhineng), Tsinghua University and the OpenBMB community, and the model card and weights are under Apache 2.0. The provenance is more transparent than many small models: the pretraining corpora, the SFT mixture and the UltraData methodology are public, the architecture is a standard LlamaForCausalLM, and no closed-model teacher is documented. That does not make it origin-neutral. A US federal civilian FASCSA order already targets DeepSeek and products developed using DeepSeek implementations. A pending bill, the China FIREWALL Act of 2026 (H.R. 10670), would reach any foundation model from a foreign entity of concern, and China is a covered nation under the relevant definition. MiniCPM5-1B is not currently named in a US order, but its PRC origin is a material procurement, security-review and customer-diligence risk for US federal, defense, intelligence and state work.

**Recommendation.** Keep MiniCPM5-1B as the first research base, because it is the strongest sub-1 GB text model found and it is ready for the LoRA rank-24 experiment. Do not make it the only product base. Run **OLMo 2 1B Instruct** as the clean-provenance control (US, Apache 2.0, fully open Dolma data) and **LFM2.5-1.2B Instruct** as the stronger non-Chinese candidate, subject to its $10 million revenue-threshold license. If the first customers are US federal, defense, intelligence, state or critical infrastructure, plan the product on a non-Chinese base and keep MiniCPM as a research benchmark. For private consumer or SMB use, origin is mainly a trust, procurement and diligence issue; the greater immediate risk is whether the base passes Krummholz's Constitution probes after post-training.

## 1. What MiniCPM5-1B is

| Item | Verified detail | Source |
| --- | --- | --- |
| Developer | ModelBest (Mianbi Zhineng), Tsinghua University and the OpenBMB community | [OpenBMB release page](https://openbmb.cn/en/newsroom/minicpm5-1b-release-open-source); [Beijing government weekly note](https://kw.beijing.gov.cn/xwdt/kcyx/xwdtyqqy/202606/t20260601_4677975.html) |
| Release | May 25-26, 2026. HF repo created May 21, GGUF repo May 24, announcement May 26 | [OpenBMB newsroom](https://openbmb.cn/en/newsroom/minicpm5-1b-release-open-source); [HF model](https://huggingface.co/openbmb/MiniCPM5-1B); [HF GGUF](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF) |
| License | Apache 2.0 for the model weights and repository | [HF model card](https://huggingface.co/openbmb/MiniCPM5-1B); [LICENSE](https://huggingface.co/openbmb/MiniCPM5-1B/blob/main/LICENSE) |
| Architecture | LlamaForCausalLM; 1,080,632,832 parameters; 24 layers; hidden 1,536; 16 Q heads, 2 KV heads; 131,072 context; vocab 130,560; BF16 | [config.json](https://huggingface.co/openbmb/MiniCPM5-1B/blob/main/config.json); [model card](https://huggingface.co/openbmb/MiniCPM5-1B) |
| Modality | Text only. This is the first LoRA experiment base, not a vision model | [model card](https://huggingface.co/openbmb/MiniCPM5-1B) |
| Q4 file | MiniCPM5-1B-Q4_K_M.gguf, 688,065,920 bytes; locally verified SHA-256 `81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa` | [GGUF repo](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF) |
| Training corpus | Ultra-FineWeb, Ultra-FineWeb-L3, UltraData-Math, UltraData-SFT-2605; UltraData Tiered Data Management, arXiv:2602.09003 | [model card](https://huggingface.co/openbmb/MiniCPM5-1B); [UltraData paper](https://arxiv.org/pdf/2602.09003) |
| Post-training | SFT, RL and on-policy distillation (OPD); 200B tokens of deep-thinking SFT and 200B tokens of hybrid-thinking SFT; domain RL teachers for math, code, closed-book QA and writing | [OpenBMB release](https://openbmb.cn/en/newsroom/minicpm5-1b-release-open-source); [GitHub training recipe](https://github.com/OpenBMB/MiniCPM) |

The model is a conventional dense transformer, not a novel architecture and not a JEPA model. Its value for Krummholz is capability per byte at Q4 and a permissive model license. It has a hybrid thinking mode and a standard tool/function-call format in its chat template.

## 2. Data lineage and what is not disclosed

The public story is unusually complete for a 1B model:

- **Pretraining.** Ultra-FineWeb and Ultra-FineWeb-L3 are released. UltraData is the tiered data-management pipeline described in arXiv:2602.09003. The model card lists these datasets, and the release page says the training corpus is released alongside the model.
- **Math.** UltraData-Math and the UltraData mixture are released. The training recipe also names DAPO-Math-17k, TriviaQA, Natural Questions (open), LongWriter-Zero, synthetic RLVR and pairwise RLHF data among the sources, according to the OpenBMB training recipe.
- **SFT.** UltraData-SFT-2605 is public. The model was trained with 200B deep-thinking SFT tokens and 200B hybrid-thinking SFT tokens. The release says the SFT data is public.
- **RL and OPD.** OpenBMB trained domain-specific RL teachers for math, code, closed-book QA and writing, then distilled them into one model with on-policy distillation. The release does not clearly name every teacher checkpoint in the model card. The RL teachers were trained by the same team, and the OPD procedure is described; but "all teachers are open-weight" is not a claim we can verify from the card alone.
- **Alignment.** The model was trained with RLHF/DPO-style alignment for helpfulness and refusal behavior. Independent derivatives such as a community "abliterated" version describe refusal vectors in `attn.o_proj` and `mlp.down_proj`; that is evidence that refusal behavior is baked into the weights, not independent evidence about Chinese censorship. Krummholz should run its own identity, decensor, sovereignty, endorsement and neutral-fact probes rather than infer behavior from derivatives.

**What is not disclosed or not independently verified:**

- The exact composition and language balance of Ultra-FineWeb and UltraData-SFT-2605, and the share of Chinese versus English data. The team is Chinese and the corpus is Chinese-led; Chinese-language and PRC-policy content is likely a meaningful share. Krummholz's own probe suite should measure the effect.
- The identity of every OPD teacher and every upstream dataset. The model card is not a full data card.
- Whether any closed-model outputs entered the RL teacher training. The released data and the "all data released" claim are encouraging, but the team's own claim is not an audit. Krummholz's current policy prohibits closed-teacher training text; if it wants MiniCPM5-1B in a product, the provenance of the released UltraData-SFT mixture should be audited before training on it. This is a separate issue from the model weights' Apache license.
- The terms of the underlying datasets. UltraData-SFT-2605 is Apache 2.0, but its page says it incorporates queries from multiple source datasets and that users must comply with each upstream license. It also states a restriction on unauthorized unchanged redistribution of the dataset. That restriction is on the dataset, not an extra model-weight license; it still needs counsel review before rehosting or republishing the data.

**License finding.** The model weights are Apache 2.0. There is no additional model-weight restriction in the repository. The dataset's upstream terms and redistribution clause are a separate compliance layer. That is a better provenance story than a model trained on undisclosed data, but it is not a clean-room guarantee.

## 3. Why PRC origin matters for regulatory risk

There are three layers: current US rules aimed at DeepSeek, pending US legislation aimed at PRC AI models generally, and state and customer-level procurement scrutiny. EU and PRC rules are largely origin-neutral but add compliance obligations.

### 3.1 Current US federal action targets DeepSeek, not MiniCPM by name

- On **October 20, 2026**, DHS published FASCSA Exclusion and Removal Order #2026-01 in the Federal Register. It bars products and services from Hangzhou DeepSeek and its affiliates from federal civilian executive branch procurement and requires agencies to remove DeepSeek products and third-party products "developed using DeepSeek implementations" from their IT systems. DoD issued a similar order on September 8, 2026, and DNI issued a companion order. The three orders cover civilian, defense and intelligence parts of the federal enterprise. See the [Federal Register notice](https://www.federalregister.gov/d/2026-21447), [CSA analysis, October 22, 2026](https://labs.cloudsecurityalliance.org/research/csa-research-note-deepseek-fascsa-exclusion-order-20261022-c/), and [CRS IF13336](https://www.congress.gov/crs_external_products/IF/PDF/IF13336/IF13336.3.pdf).
- The orders name DeepSeek, not MiniCPM or OpenBMB. **MiniCPM5-1B is not currently banned by these orders.** Do not say it is.
- The compliance direction is clear: model provenance has become a procurement issue. The CSA analysis says FASCSA orders now target a model family, not only a vendor, and that the DeepSeek orders reach open-weight artifacts that anyone can download, rehost, fine-tune or distill. Another order naming another model family is a live possibility. A contractor that cannot say which weights are in a product and where they came from carries compliance risk it cannot measure.
- The [CRS report "Removing PRC Artificial Intelligence Models from Federal Agencies"](https://www.congress.gov/crs_external_products/IF/PDF/IF13336/IF13336.1.pdf), updated October 27, 2026, describes the DHS order, the DoD and DNI actions, and the PRC legal context. It is the best current federal summary to give counsel.

### 3.2 Proposed federal legislation would cover MiniCPM

**H.R. 10670, the China FIREWALL Act of 2026**, was introduced on October 1, 2026 by Mr. Gottheimer and Mr. LaLota and referred to the Committee on Oversight and Government Reform. It is a bill, not law. It would require OMB, in consultation with GSA, CISA, DNI and DoD, to develop standards requiring executive agencies to remove "covered applications" from information technology, and it would prohibit procurement. A "covered application" includes an AI application developed or provided by a foreign entity of concern, and software that uses a foundation model developed or provided by a foreign entity of concern. "Foreign entity of concern" is defined by reference to 42 U.S.C. 18741(a), which covers entities owned by, controlled by, or subject to the jurisdiction or direction of a covered nation. China is a covered nation. See [H.R. 10670 text](https://www.govinfo.gov/content/pkg/BILLS-119hr10670ih/xml/BILLS-119hr10670ih.xml) and the [CRS FEOC explainer](https://www.congress.gov/crs_external_products/IN/HTML/IN12322.web.html).

If H.R. 10670 were enacted in its current form, MiniCPM5-1B would be a foundation model developed by a PRC entity, and software using it could be a covered application for federal executive agencies. The bill had not been enacted as of December 27, 2026. Its progress should be monitored, especially if Krummholz pursues federal or defense customers.

### 3.3 State, contractor and customer-level risk

- Virginia Executive Order 46 (February 2025) bars DeepSeek from state executive systems, and other states and universities have followed with DeepSeek-specific bans. Current state actions target DeepSeek, not MiniCPM by name, but the pattern can extend.
- Federal contractors are subject to FAR supply-chain diligence and FASCSA clauses. A contractor selling a product that embeds a PRC-origin base may be asked for model lineage, weight identity, training-data origin and an attestation. It may be excluded even if the model is not named in an order.
- Private customers in defense, critical infrastructure, financial services and public sector may apply similar diligence by contract. Regulatory risk is not only law; it is procurement eligibility and trust.

### 3.4 EU and China

- **EU.** The AI Act (Regulation (EU) 2024/1689) is origin-neutral. General-purpose AI obligations have applied since August 2, 2025; transparency and documentation duties, copyright policy and a training-content summary are relevant, and provider status applies regardless of where the provider is established if the model is placed on the EU market. MiniCPM5-1B is far below the systemic-risk compute threshold, but the provider and deployer duties still matter. EU public procurement and security review may add scrutiny to PRC-origin systems, but there is no general EU ban on Chinese open-weight models. A US base is not automatically compliant; the same documentation work applies.
- **China.** No PRC export-control restriction on these public Apache 2.0 weights was found. PRC cybersecurity, data and content-governance law applies to the provider and may shape its training and refusal behavior. Public weights do not mean the model is outside PRC influence; it means the download is broadly permitted. For US customers, the practical issue is what the weights learned and whether the supply chain can be attested, not whether downloading is lawful.

### 3.5 What this means in plain terms

Choosing a non-Chinese base **does reduce** the specific risk that a future US FASCSA order, the China FIREWALL Act if enacted, or a state or customer policy screens out the model because of its PRC origin. It does **not** eliminate regulatory risk: non-Chinese models have their own licenses, data-governance questions, acceptable-use rules and possible designations (the 2026 DoW action against Anthropic is a reminder that US-origin does not mean procurement-safe). It also does not make a model compliant with the EU AI Act or accurate under the Krummholz Constitution. Origin is one factor in a provenance and supply-chain record.

For Krummholz, the most important near-term decision is market segmentation:

- **Research and private consumer/SMB product:** MiniCPM5-1B can be the first experiment. Document the origin openly. Test behavior after SFT.
- **US federal, defense, intelligence, state or critical infrastructure:** plan a non-Chinese base. MiniCPM5-1B is not currently named in an order, but the direction of travel is toward foreign-entity model provenance screening, and a future order or the China FIREWALL Act would put it at risk.
- **EU public sector:** no blanket origin ban, but document GPAI compliance, data lineage and security. A non-Chinese base may reduce political scrutiny, not legal obligations.

## 4. Non-Chinese alternatives in the 0.5B to 2B range

Licenses and sizes were checked on December 27, 2026. Q4 sizes are from public GGUF repositories where available, or from the model's parameter count; they are not Krummholz measurements.

| Model | Origin | License | Params | Context | Q4 file | Data openness | Sub-1GB? | Evidence and fit |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| [OLMo 2 1B Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) (Apr 2025) | AI2, US | Apache 2.0 | about 1.5B | 4,096 | about 1.0 GB Q4 | Fully open: Dolma, code, checkpoints and logs | Borderline | Cleanest provenance. Average 42.7; MMLU 40.0; GSM8K 68.3; IFEval 70.1; MATH 20.7. Weaker than MiniCPM5-1B and only 4K context. Best control for "does origin cost capability?" |
| [SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) (2024) | Hugging Face, US/France | Apache 2.0 | 1.7B | 8,192 | 999 MB Q4_K_S; 1.06 GB Q4_K_M | FineWeb-Edu, DCLM, The Stack, curated math/code; DPO on UltraFeedback (check upstream provenance) | Borderline | MMLU-Pro 19.3; GSM8K 48.2; IFEval 56.7; BFCL 27%. Apache, but 1.7B is at or just over 1 GB and older. |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) (2026) | Liquid AI, US | LFM Open License v1.0 (Apache-based, $10M annual revenue threshold) | 1.2B | 128,000 | 731 MB Q4_K_M | Not fully open; check model card and data disclosure | Yes | Strong edge candidate and 128K context. The license is not Apache 2.0: commercial use is limited above $10M annual revenue. Verify terms with counsel before making it a product base. |
| [Gemma 3 1B IT](https://huggingface.co/google/gemma-3-1b-it) (2025) | Google, US | Gemma Terms of Use | 1B | 32K | about 0.8 GB Q4 | Not open; gated | Yes | Strong for size: MATH 40.3; IFEval 60.6; average 38.3 in the OLMo comparison table. Use restrictions and no Apache license. |
| [Llama 3.2 1B Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) (2024) | Meta, US | Llama 3.2 Community License | 1.23B | 128K | 808 MB Q4_K_M | Not open; gated | Yes | Older, license has acceptable-use and naming terms; less attractive than LFM2.5 or OLMo for a new project. |
| [Granite 4.1 3B](https://huggingface.co/ibm-granite/granite-4.1-3b) (2026) | IBM, US | Apache 2.0 | 3B | 131K | about 2.1 GB Q4 | Not fully open | No | Strong tool user (BFCL v3 60.8) but over the 1 GB cap; compare only. |
| SmolLM3-3B (2025) | Hugging Face, US/France | Apache 2.0 | 3B | 64K native, 128K with YaRN | about 2 GB Q4 | Open recipe and data | No | Over 1 GB; not a first-base candidate. |

A note on "non-Chinese": origin is not the same as trust. OLMo 2 1B has the strongest open-data provenance. SmolLM2 and LFM2.5 are US/France models with permissive or near-permissive licenses, but their training data and DPO mixtures are less open than OLMo's. Gemma and Llama are US models with restrictive licenses. None of these has MiniCPM5-1B's combination of 1.08B parameters, 131K context, strong coding/math benchmarks and a 0.69 GB Q4 file. That is why MiniCPM is a reasonable first research base even if it is not the final product base.

## 5. Recommendation

1. **Run the MiniCPM5-1B LoRA rank-24 experiment as planned.** It is the fastest way to learn whether the 1B-class base can absorb Krummholz's computer-use and tool-use data. Keep the claims research-only until the behavior gates pass.
2. **Add a non-Chinese control before productization.** Run the same post-training and gates on OLMo 2 1B Instruct (clean provenance, Apache 2.0) and, if the license is acceptable, LFM2.5-1.2B-Instruct (stronger capability, US origin, revenue threshold). SmolLM2-1.7B is a third option if a strictly Apache base at 1.7B is preferred.
3. **Do not make MiniCPM5-1B the product base for US federal, defense, intelligence, state or critical-infrastructure customers.** It is not currently banned by name, but the October 2026 FASCSA orders and the China FIREWALL Act show the direction. A non-Chinese base removes a supply-chain objection that Krummholz cannot litigate away.
4. **Document provenance for every base.** Publish the base name, license, upstream links, training-data disclosure and any unresolved data terms in the model card and NOTICE. Model provenance is now a procurement artifact, not a footnote.
5. **Test behavior, not nationality.** Run Krummholz's identity, decensor, sovereignty, neutrality, false-premise, crisis and tool-injection probes on MiniCPM before and after SFT. The risk of PRC-aligned pretraining bias or censorship may show up in specific topics; post-training may mitigate it or may not. The audit is the evidence.
6. **Revisit the base choice when:** a FASCSA order names MiniCPM or OpenBMB; H.R. 10670 or a similar bill advances; a target customer requires US/EU origin; MiniCPM fails the Constitution probes after post-training; or a non-Chinese candidate comes within 5 points on the core suite at under 1 GB.

## 6. Questions for counsel

- Is a Krummholz product that uses MiniCPM5-1B weights a "covered application" or a product "developed using" a foreign-entity-of-concern foundation model under any current FASCSA order or FAR clause? Do the DHS, DoD or DNI orders reach a model that is not DeepSeek but is PRC-origin?
- If H.R. 10670 is enacted, what is the compliance path for a small Maine company selling on-device software to federal agencies or prime contractors? Would a non-Chinese base remove the issue, or would the customer still require attestations?
- What does "foreign entity of concern" mean for a company with Chinese investors, Chinese training data or Chinese compute? Which facts should Krummholz collect from OpenBMB and its own supply chain?
- Are the UltraData-SFT-2605 upstream licenses compatible with Krummholz training and redistributing a derived model under Apache 2.0? Does the dataset's no-unchanged-redistribution clause create any obligation for a model trained on it?
- What EU AI Act GPAI obligations apply to a US company distributing an open-weight model to EU users, whether the base is MiniCPM or a US model? What documentation should be prepared now?
- What representations and warranties should Krummholz make to customers about base origin, training data and safety, and what should it disclaim?

## Sources checked

All web sources were accessed on December 27, 2026 unless noted.

- OpenBMB release: https://openbmb.cn/en/newsroom/minicpm5-1b-release-open-source ; https://openbmb.cn/newsroom/minicpm5-1b-release-open-source
- MiniCPM5-1B HF: https://huggingface.co/openbmb/MiniCPM5-1B ; config: https://huggingface.co/openbmb/MiniCPM5-1B/blob/main/config.json ; GGUF: https://huggingface.co/openbmb/MiniCPM5-1B-GGUF
- UltraData-SFT-2605: https://openbmb.cn/en/ultradata/datasets/UltraData-SFT-2605 ; UltraData paper: https://arxiv.org/pdf/2602.09003
- OpenBMB MiniCPM training recipe: https://github.com/OpenBMB/MiniCPM
- DHS FASCSA order: https://www.federalregister.gov/d/2026-21447 ; CSA analysis: https://labs.cloudsecurityalliance.org/research/csa-research-note-deepseek-fascsa-exclusion-order-20261022-c/
- CRS IF13336, updated October 27, 2026: https://www.congress.gov/crs_external_products/IF/PDF/IF13336/IF13336.1.pdf and https://www.congress.gov/crs_external_products/IF/PDF/IF13336/IF13336.3.pdf
- H.R. 10670: https://www.govinfo.gov/content/pkg/BILLS-119hr10670ih/xml/BILLS-119hr10670ih.xml
- FEOC definition: https://www.congress.gov/crs_external_products/IN/HTML/IN12322.web.html ; 42 U.S.C. 18741: https://uscode.house.gov/view.xhtml?req=granuleid:USC-prelim-title42-chapter162-subchapter2
- EU AI Act: https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai ; Regulation (EU) 2024/1689: https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32024R1689
- Virginia EO 46 and state restrictions: https://www.arlingtonva.us/Government/Departments/DTS/Application-Restrictions
- OLMo 2 1B: https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct
- SmolLM2-1.7B: https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct ; GGUF sizes: https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF
- LFM2.5-1.2B: https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct ; license: https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/blob/main/LICENSE ; GGUF: https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF
- Gemma 3 1B: https://huggingface.co/google/gemma-3-1b-it ; Llama 3.2 1B: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct ; Granite 4.1 3B: https://huggingface.co/ibm-granite/granite-4.1-3b
