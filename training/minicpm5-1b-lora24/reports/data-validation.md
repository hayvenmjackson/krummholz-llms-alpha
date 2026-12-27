# Agentic computer-use data validation

Generated: 2026-12-27 13:58 Eastern Standard Time (local time). Contract: `agentic-sft-v1`.

**Status: PASS**. Rows: train 2713, val 536. Errors: 0, warnings: 0. Overlong rows dropped at 4096: train 0, val 0.

## Inputs

| Split | File | Rows | Bytes | SHA-256 |
| --- | --- | ---: | ---: | --- |
| train | `C:\Users\hayve\DATASETS\agentic-computer-use\train.jsonl` | 2713 | 27112272 | `de0cc3658ed8a5f005beeef1a610d97b6c668a7229b7fc73632e65762a4b62a1` |
| val | `C:\Users\hayve\DATASETS\agentic-computer-use\val.jsonl` | 536 | 4922895 | `5d6aeed6184261127b74b8aabc5d77c1d11a3d6d8bf437e9e9b24a487bb763ed` |

Tokenizer: `C:\Users\hayve\Models\MiniCPM5-1B\hf`, tokenizer.json `3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81`, template `7451a05cf1e28a79d97d7c0bc951028c0b1915119bf9046acd06a0e3d931f47c`.

## Length distribution (tokens, real tokenizer)

| Split | n | mean | p50 | p90 | p95 | p99 | max | over max | dropped % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 2713 | 3100.4 | 3090.0 | 3980.0 | 3991.0 | 3996.0 | 4000 | 0 | 0.0 |
| val | 536 | 2822.8 | 2983.0 | 3733.5 | 3867.0 | 3978.3 | 3991 | 0 | 0.0 |

Supervised assistant tokens per split (train/val mean): 38.2 / 38.3.

## Coverage

### train

- sources: {"gui-wm/agentnet-success-v1": 1810, "gui-wm/agentnet-partial-and-fail-v1": 903}
- licenses: {"Apache-2.0": 2713}
- categories: {"desktop_a11y": 2713}
- task_types: {"next_action": 2712, "trajectory": 1}
- apps: {"chrome": 760, "vs_code": 552, "gimp": 436, "libreoffice_calc": 419, "libreoffice_impress": 376, "vlc": 107, "libreoffice_writer": 63}
- provenances: {"Qwen3.8-27B (open-weight) walker and judge over OSWorld Ubuntu; AgentNet human task instruction; accessibility tree captured from the OS": 2713}
- kinds: {"next_action": 2712, "trajectory": 1}
- outcomes: {"success": 1810, "failure": 620, "partial": 283}
- policy_models: {"Qwen3.8-27B": 2713}
- judged_behaviours: {"reasonable": 1865, "unreasonable": 848}
- meta_actions: {"click_element": 2136, "click_at": 476, "press_keys": 114, "type_text": 61, "scroll": 3}
- tool_call_names: {"click_element": 2136, "click_at": 476, "press_keys": 114, "type_text": 61, "scroll": 3}
- rows with tool calls: 2713; rows text only: 0; rows with reasoning: 2713; finish tool calls: 0

### val

- sources: {"gui-wm/agentnet-success-v1": 487, "gui-wm/agentnet-partial-and-fail-v1": 49}
- licenses: {"Apache-2.0": 536}
- categories: {"desktop_a11y": 536}
- task_types: {"next_action": 536}
- apps: {"libreoffice_writer": 198, "chrome": 134, "gimp": 120, "os": 49, "libreoffice_calc": 35}
- provenances: {"Qwen3.8-27B (open-weight) walker and judge over OSWorld Ubuntu; AgentNet human task instruction; accessibility tree captured from the OS": 536}
- kinds: {"next_action": 536}
- outcomes: {"success": 487, "partial": 49}
- policy_models: {"Qwen3.8-27B": 536}
- judged_behaviours: {"reasonable": 536}
- meta_actions: {"click_element": 394, "click_at": 125, "type_text": 19, "press_keys": 8}
- tool_call_names: {"click_element": 394, "click_at": 125, "type_text": 19, "press_keys": 8}
- rows with tool calls: 536; rows text only: 0; rows with reasoning: 536; finish tool calls: 0

## Template round-trip

- train: rows rendered 2713, assistant spans checked 2718, tool calls rendered/expected 2790/2790, tool responses rendered/expected 34/34, tool-call round-trip mismatches 0
- val: rows rendered 536, assistant spans checked 536, tool calls rendered/expected 546/546, tool responses rendered/expected 0/0, tool-call round-trip mismatches 0

## Checks

- PASS: non_empty_splits (train=2713 val=536)
- PASS: schema_and_roles (0 schema/split error(s), 0 warning(s))
- PASS: train_val_leakage (no id, content, task_id or trajectory_id overlap)
- PASS: assistant_turns_present (3254 assistant turn(s) across both splits)
- PASS: tokenizer_matches_pinned_revision (tokenizer.json and chat_template.jinja match config expected_sha256)
- PASS: template_roundtrip_train (rows 2713, calls 2790/2790, responses 34/34, roundtrip mismatches 0)
- PASS: template_roundtrip_val (rows 536, calls 546/546, responses 0/0, roundtrip mismatches 0)
- PASS: length_budget_train (max_seq_length=4096; 0 overlong row(s), 0.0% of split)
- PASS: length_budget_val (max_seq_length=4096; 0 overlong row(s), 0.0% of split)
- PASS: reasoning_think_blocks (reasoning_content turns and <think> blocks in assistant spans match)
- PASS: split_sizes (train=2713, val=536)
- PASS: pii_scan (no email/phone/SSN regex signals)
