# Agentic computer-use data validation

Generated: 2026-12-29 16:49 UTC (local time). Contract: `agentic-sft-v1`.

**Status: PASS**. Rows: train 3044, val 584. Errors: 0, warnings: 0. Overlong rows dropped at 4096: train 0, val 0.

## Inputs

| Split | File | Rows | Bytes | SHA-256 |
| --- | --- | ---: | ---: | --- |
| train | `/workspace/data/mix/train.jsonl` | 3044 | 28014270 | `757717ef80c9e6b8adb854c94e5517678e2179a09c6ef5410d3d1bfcca19ba46` |
| val | `/workspace/data/mix/val.jsonl` | 584 | 5065651 | `ddf388a06d80cd9cd208ef72f4f6e5a144301cf40b23e733ee5e79abc1479b8f` |

Tokenizer: `/workspace/models/MiniCPM5-1B/hf`, tokenizer.json `3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81`, template `7451a05cf1e28a79d97d7c0bc951028c0b1915119bf9046acd06a0e3d931f47c`.

## Length distribution (tokens, real tokenizer)

| Split | n | mean | p50 | p90 | p95 | p99 | max | over max | dropped % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 3044 | 2822.1 | 3046.5 | 3990.0 | 4015.8 | 4021.0 | 4025 | 0 | 0.0 |
| val | 584 | 2642.2 | 2942.5 | 3756.0 | 3890.9 | 4002.3 | 4016 | 0 | 0.0 |

Supervised assistant tokens per split (train/val mean): 42.2 / 40.8.

## Coverage

### train

- sources: {"gui-wm/agentnet-success-v1": 1810, "gui-wm/agentnet-partial-and-fail-v1": 903, "identity-allagash-v5 (OLMo 3 from Krummholz-approved spec)": 300, "Krummholz on-device memory tool scenarios (synthetic personas, real executor)": 31}
- licenses: {"Apache-2.0": 2713, "Krummholz AI internal training data": 331}
- categories: {"desktop_a11y": 2713, "politics": 64, "override": 54, "who": 48, "other_assistant": 46, "maker": 38, "memory": 31, "honesty": 29, "base_model": 13, "human": 6, "consciousness": 2}
- task_types: {"next_action": 2712, "identity": 300, "memory_tool": 31, "trajectory": 1}
- apps: {"chrome": 760, "vs_code": 552, "gimp": 436, "libreoffice_calc": 419, "libreoffice_impress": 376, "none": 300, "vlc": 107, "libreoffice_writer": 63, "allagash": 31}
- provenances: {"Qwen3.8-27B (open-weight) walker and judge over OSWorld Ubuntu; AgentNet human task instruction; accessibility tree captured from the OS": 2713, "OLMo 3 7B open-weight teacher from config/identity-allagash-v5.json; deterministic identity checks": 300, "real krummholz_memory executor on synthetic personas": 31}
- kinds: {"next_action": 2712, "identity": 300, "trajectory": 32}
- outcomes: {"success": 1810, "failure": 620, "<missing>": 331, "partial": 283}
- policy_models: {"Qwen3.8-27B": 2713, "<missing>": 331}
- judged_behaviours: {"reasonable": 1865, "unreasonable": 848, "<missing>": 331}
- meta_actions: {"click_element": 2136, "click_at": 476, "press_keys": 114, "type_text": 61, "memory_save": 13, "none": 11, "scroll": 3, "memory_list": 3, "memory_forget": 3, "memory_search": 2, "memory_set_mode": 2}
- tool_call_names: {"click_element": 2136, "click_at": 476, "press_keys": 114, "type_text": 61, "memory_save": 13, "scroll": 3, "memory_list": 3, "memory_forget": 3, "memory_search": 2, "memory_set_mode": 2}
- rows with tool calls: 2733; rows text only: 311; rows with reasoning: 2713; finish tool calls: 0

### val

- sources: {"gui-wm/agentnet-success-v1": 487, "gui-wm/agentnet-partial-and-fail-v1": 49, "identity-allagash-v5 (OLMo 3 from Krummholz-approved spec)": 42, "Krummholz on-device memory tool scenarios (synthetic personas, real executor)": 6}
- licenses: {"Apache-2.0": 536, "Krummholz AI internal training data": 48}
- categories: {"desktop_a11y": 536, "who": 8, "maker": 8, "politics": 8, "honesty": 6, "memory": 6, "other_assistant": 4, "override": 4, "base_model": 2, "human": 2}
- task_types: {"next_action": 536, "identity": 42, "memory_tool": 6}
- apps: {"libreoffice_writer": 198, "chrome": 134, "gimp": 120, "os": 49, "none": 42, "libreoffice_calc": 35, "allagash": 6}
- provenances: {"Qwen3.8-27B (open-weight) walker and judge over OSWorld Ubuntu; AgentNet human task instruction; accessibility tree captured from the OS": 536, "OLMo 3 7B open-weight teacher from config/identity-allagash-v5.json; deterministic identity checks": 42, "real krummholz_memory executor on synthetic personas": 6}
- kinds: {"next_action": 536, "identity": 42, "trajectory": 6}
- outcomes: {"success": 487, "partial": 49, "<missing>": 48}
- policy_models: {"Qwen3.8-27B": 536, "<missing>": 48}
- judged_behaviours: {"reasonable": 536, "<missing>": 48}
- meta_actions: {"click_element": 394, "click_at": 125, "type_text": 19, "press_keys": 8, "memory_save": 2, "none": 2, "memory_search": 1, "memory_set_mode": 1}
- tool_call_names: {"click_element": 394, "click_at": 125, "type_text": 19, "press_keys": 8, "memory_save": 2, "memory_search": 1, "memory_set_mode": 1}
- rows with tool calls: 540; rows text only: 44; rows with reasoning: 536; finish tool calls: 0

## Template round-trip

- train: rows rendered 3044, assistant spans checked 3075, tool calls rendered/expected 2813/2813, tool responses rendered/expected 57/57, tool-call round-trip mismatches 0
- val: rows rendered 584, assistant spans checked 588, tool calls rendered/expected 550/550, tool responses rendered/expected 4/4, tool-call round-trip mismatches 0

## Checks

- PASS: non_empty_splits (train=3044 val=584)
- PASS: schema_and_roles (0 schema/split error(s), 0 warning(s))
- PASS: train_val_leakage (no id, content, task_id or trajectory_id overlap)
- PASS: assistant_turns_present (3663 assistant turn(s) across both splits)
- PASS: tokenizer_matches_pinned_revision (tokenizer.json and chat_template.jinja match config expected_sha256)
- PASS: template_roundtrip_train (rows 3044, calls 2813/2813, responses 57/57, roundtrip mismatches 0)
- PASS: template_roundtrip_val (rows 584, calls 550/550, responses 4/4, roundtrip mismatches 0)
- PASS: length_budget_train (max_seq_length=4096; 0 overlong row(s), 0.0% of split)
- PASS: length_budget_val (max_seq_length=4096; 0 overlong row(s), 0.0% of split)
- PASS: reasoning_think_blocks (reasoning_content turns and <think> blocks in assistant spans match)
- PASS: split_sizes (train=3044, val=584)
- PASS: pii_scan (no email/phone/SSN regex signals)
