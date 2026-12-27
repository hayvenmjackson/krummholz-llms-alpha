# Krummholz AgentNet accessibility next-action dataset v1

**Version:** 1.0 (working name `krummholz-agentnet-a11y-next-action-v1`)  
**Date:** December 27, 2026  
**Owner:** Krummholz AI LLC, Belfast, Maine  
**Contact:** info@krummholz.ai  
**License of the converted dataset:** Apache 2.0, subject to the upstream notices below  
**Status:** Research dataset for the first MiniCPM5-1B LoRA rank-24 SFT experiment. Not a release artifact.

## 1. Summary

This is a text-only, freely licensed dataset of Ubuntu desktop computer-use transitions, converted from the `gui-wm/agentnet-success-v1` and `gui-wm/agentnet-partial-and-fail-v1` releases. Each row gives a task, the current accessibility-tree screen table, prior actions and a target next action. The model is asked to choose one tool call (`click_element`, `click_at`, `type_text`, `press_keys` or `scroll`) from the available tools.

- **Train:** 2,713 rows, 8,411,316 tokens, maximum 4,000 tokens per row.
- **Validation:** 536 rows, 1,513,025 tokens, maximum 3,991 tokens per row.
- **Clean ablation slice:** `train_clean.jsonl`, 1,865 rows filtered to rows whose trajectory was judged reasonable. It is derived from the locked `train.jsonl` after the freeze and is not pinned in `data.lock.json`; regenerate it by filtering `meta.training_slice == "clean"`.
- **Review sample:** `samples.jsonl`, 32 rows (24 train plus 8 validation; overlaps by design).
- **Modality:** text only. No screenshots, no XML, no raw accessibility bytes and no images are in the JSONL.
- **Format:** `agentic-sft-v1` with the documented `meta.kind == "next_action"` extension. See `SCHEMA.md`.
- **Platform:** Ubuntu desktop, applications Chrome, VS Code, GIMP, LibreOffice Calc, Impress and Writer, VLC, and one held-out OS family.

## 2. Intended use

Use this dataset for supervised fine-tuning of a text-only model on next-action computer use: given a task, prior actions and a compact accessibility table, predict the next structured tool call. The first intended consumer is `openbmb/MiniCPM5-1B` with the configuration in `krummholz-llms-alpha/training/minicpm5-1b-lora24/`.

It is not:

- a vision dataset, a screenshot-grounding dataset, a mobile dataset, a browser DOM dataset or an MCP/API dataset;
- a full multi-step agent trajectory corpus (2,712 of 2,713 train rows are next-action, and all 536 validation rows are next-action; there is one full trajectory);
- a benchmark or a capability proof;
- a license to redistribute third-party screenshots, OS UI content or web content. Screenshots were excluded.

## 3. Composition

### 3.1 Counts

| Split | Rows | Tokens | Max | Sources | Notes |
| --- | ---: | ---: | ---: | --- | --- |
| Train | 2,713 | 8,411,316 | 4,000 | `agentnet-success-v1` 1,810; `agentnet-partial-and-fail-v1` 903 | 2,712 next-action plus 1 full trajectory |
| Train clean | 1,865 | about 5.8M | 4,000 | reasonable trajectories only | `judged_behaviour == "reasonable"`; high-precision ablation |
| Validation | 536 | 1,513,025 | 3,991 | `agentnet-success-v1` 487; `agentnet-partial-and-fail-v1` 49 | 100% reasonable; task and app-family transfer split |
| Samples | 32 | n/a | n/a | 24 train plus 8 validation | review only |

The validation split is 16.50% of 3,249 rows.

### 3.2 Train coverage

- **Apps:** Chrome 760, VS Code 552, GIMP 436, LibreOffice Calc 419, LibreOffice Impress 376, VLC 107, LibreOffice Writer 63.
- **Outcomes:** success 1,810, failure 620, partial 283.
- **Judge:** reasonable 1,865, unreasonable 848. The judge is trajectory-level, not per branch.
- **Training slices:** clean 1,865, recovery branch 610, exploratory branch 238.
- **Candidate origin:** policy-diverse 1,183, uniform-element 664, policy-sampled 758, spine 108.
- **Tools:** click_element 2,136, click_at 476, press_keys 114, type_text 61, scroll 3. 2,790 tool calls and 34 tool responses; 2,717 assistant reasoning turns.

### 3.3 Validation coverage and split

- **Apps:** LibreOffice Writer 198, Chrome 134, GIMP 120, OS family 49, LibreOffice Calc 35. The `os` family is a held-out app family. Impress, VS Code and VLC are absent from validation.
- **Outcomes:** success 487, partial 49. There are no failure rows in validation, so failure recovery is not directly measured by validation.
- **Split source:** publisher 487 plus `app_family_holdout` 49.
- Whole source tasks and recordings follow the publisher split. No task, trajectory or content hash overlaps train and validation. Validation is a task and app-family transfer split, not an in-distribution random split.

## 4. Provenance

The chain is:

1. **AgentNet human tasks.** `xlangai/AgentNet` (MIT, revision `d76ee50a63fad81cfdbe576416757d7c2091ed50`). Only human task instructions are used. AgentNet's Claude 3.7 Sonnet reasoning traces are excluded.
2. **OSWorld Ubuntu runtime.** Accessibility trees are captured from OSWorld Ubuntu snapshots (`xlang-ai/OSWorld`, Apache 2.0). OSWorld is used as the environment, not as a benchmark: no OSWorld tasks or evaluation scores are in this dataset.
3. **gui-wm AgentNet walks.** `gui-wm/agentnet-success-v1` (Apache 2.0, revision `42d286611419d9af460d6b21201a8d15c771082d`) and `gui-wm/agentnet-partial-and-fail-v1` (Apache 2.0, revision `57306d1f665936e5c4e10aa0568ed7b0829e0499`). Both were released September 8, 2026. The walker and judge is `Qwen/Qwen3.8-27B` (Apache 2.0, revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`), an open-weight model. The `action_nl` field is used as `reasoning_content`; the `judged_why` field is used only in the one full trajectory. No closed-model text is used.
4. **Text-only conversion.** Thirty readable gui-wm parquet shards (801.8 MB, 4,711 rows) were downloaded from a 664-shard catalog. The shards are kept outside git in `raw/gui-wm/shards/`. Screenshots and raw XML/a11y bytes are not included in the JSONL. `hint_text` and `human_actual_task` are excluded to avoid route leakage and possible closed summarization.
5. **Cleanup.** 107 exact duplicate-content train rows and 2 duplicate validation rows were removed. The four initial duplicate rows and 14 rows containing one email were also addressed; see Section 7. The primary files are 2,713 train and 536 validation rows.

**Excluded sources:** AgentNet raw (Claude CoT; no accessibility tree in the release), AndroidControl (Apache 2.0, but 50 GB of TFRecords and not downloaded in the timebox), AITW (CC-BY 4.0, screenshot only), WebArena-Infinity Kimi (vision pixel coordinates, not DOM, and closed-model task generation), OS-Genesis (GPT-4o trajectories), GUI-360 (teacher provenance unverified, huge), OS-Atlas and GUI-Odyssey (grounding/screenshot only), OSWorld/WebArena/Mind2Web/ScreenSpot/tau2/BFCL (held-out evaluation), markov-ai/computer-use-large (third-party rights), WebLINX (non-commercial), WorkArena (unclear license).

## 5. License and attribution

- **Converted dataset:** Apache 2.0, with the upstream terms below. Keep the notices and attribution.
- **`gui-wm/agentnet-success-v1` and `gui-wm/agentnet-partial-and-fail-v1`:** Apache 2.0. The publisher's files are the direct source of the transitions.
- **`xlangai/AgentNet`:** MIT. Human task instructions.
- **`xlang-ai/OSWorld`:** Apache 2.0. Runtime environment only.
- **`Qwen/Qwen3.8-27B`:** Apache 2.0. Open-weight walker and judge. Qwen is a Chinese-origin open-weight model, which matters for provenance review.
- **Third-party application and website content:** the license covers the publisher's files, not third-party screenshots or OS UI. Screenshots are excluded. Accessibility text may still include application labels, user-entered fixture text and file names; review before redistribution.
- **No endorsement:** AgentNet, OSWorld, gui-wm, Qwen, Alibaba, Google, Microsoft, The Document Foundation, GIMP, VideoLAN and the other application owners did not evaluate or endorse this dataset or any Krummholz model.

## 6. Schema and compaction

- `agentic-sft-v1` with an approved `next_action` extension: a row with `meta.kind == "next_action"` may end on an assistant `tool_calls` turn with no following tool response. Full-trajectory rows end with assistant text.
- Top level: `id`, `schema_version`, `messages`, optional `tools`, `meta`.
- `tools`: `click_element(element_id, clicks?)`, `click_at(x, y, clicks?)`, `type_text(text)`, `press_keys(keys)`, `scroll(x, y, amount)`.
- `meta.actions` is the ordered tool-name list and matches the tool calls. `meta.n_steps` is the tool-call count.
- `reasoning_content` exists only when the source has open-weight Qwen `action_nl` reasoning. It is never generated by a closed model.
- Accessibility tables are compacted to fit the 4,000-token budget. The target row is always kept; decorative rows are dropped and long text is shortened. `meta.table_truncated` is true for 1,415 train rows (52.2%) and 99 validation rows (18.5%). Use the same compaction at inference or expect a distribution shift.
- Full details are in `SCHEMA.md` and `scripts/convert_guiwm.py`.

## 7. Privacy and residual risk

- **Scrubbing:** emails replaced with `[redacted-email]` (261 occurrences in final train; the 14 rows that contained `568441231@gmail.com` were changed by the lead), 10-digit phone numbers with `[redacted-phone]`, SSNs, secret values, credential URLs, `/home/<user>` with `/home/user` (762 replacements; 271 rows contain the generic path), and Windows user paths. Final scan: 0 emails, 0 10-digit phones, 0 SSNs, 0 secret values, 0 Windows/temp user paths.
- **Residual:** 246 train rows from one synthetic AgentNet form-filling task (`task_id = agentnet_chrome_3e956947512e204c`) contain the fixture name "Gigi", company "TITO", address "5th Avenue, Canberra" and a 9-digit number `568441231`. The data agent assessed this as a scripted fixture, not real personal data. It is flagged here. The strict removal predicate is `meta.task_id != "agentnet_chrome_3e956947512e204c"`; the clean slice does not guarantee removal of this task. If a privacy-sensitive deployment requires stricter handling, filter or regenerate without those rows.
- **No cookies or credentials were observed.** 176 rows mention "password" only as UI labels such as "Autofill and passwords".
- **Screenshots were never included.** Raw shards do contain screenshots; do not redistribute the raw shards without a separate review.

## 8. Limitations

1. **Next-action only.** 2,712 of 2,713 train rows and all 536 validation rows are next-action. Only one full trajectory is included. The model learns one action per prompt; multi-step state, error recovery and stop behavior are only weakly represented.
2. **Recovery branches are a label-quality bet.** 848 of 2,713 train rows (31.3%) are recovery or exploratory branches from trajectories the judge rated unreasonable; 581 have a failure outcome. They add recovery coverage but may teach actions from unsuccessful branches. `train_clean.jsonl` (1,865 rows) is the ablation.
3. **Validation is transfer.** The `os` family is unseen in train; Impress, VS Code and VLC are absent from validation; there are no failure rows. Validation loss is not an in-distribution capability number.
4. **Trajectory-level judge.** `judged_behaviour` is assigned to the trajectory, not each branch.
5. **Compaction.** Accessibility tables are truncated for 52.2% of train rows. Inference must use the same compaction; larger tables are a distribution shift.
6. **One platform and app set.** Ubuntu desktop only; no mobile, web DOM, MCP or API data. AgentNet task instructions are human-written, but the actions and reasoning are model-generated.
7. **No benchmark or release claim.** This is a training dataset; no model capability, safety, or calibration claim follows from it.
8. **Open-weight teacher provenance.** The walker, judge and reasoning text come from Qwen3.8-27B, a Chinese-origin Apache 2.0 model. That is permitted under Krummholz's open-weight teacher policy but is relevant to regulatory and customer diligence. See `research/agents/05-minicpm-provenance.md`.

## 9. Maintenance

- The trainer's `data.lock.json` pins the train and validation hashes. Do not change `train.jsonl` or `val.jsonl` after the lock without re-running validation and updating the lock.
- To rebuild, use `scripts/convert_guiwm.py --out-dir <temp>` and compare counts and hashes. The original raw source manifest is `logs/source_manifest.json`.
- To build a clean-only run, use `train_clean.jsonl` (1,865 rows) or filter `meta.training_slice == "clean"`. To remove the flagged fixture task, filter `meta.task_id == "agentnet_chrome_3e956947512e204c"`.
- To evaluate failure recovery, add new held-out failure trajectories and loop-level tasks; do not tune on the existing validation split.
