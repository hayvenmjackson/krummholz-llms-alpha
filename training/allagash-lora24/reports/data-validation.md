# Agentic computer-use data validation

Generated: 2026-12-28 18:10 UTC (local time). Contract: `agentic-sft-v1`.

**Status: PASS**. Rows: train 3335, val 608. Errors: 0, warnings: 0. Overlong rows dropped at 4096: train 0, val 0.

## Inputs

| Split | File | Rows | Bytes | SHA-256 |
| --- | --- | ---: | ---: | --- |
| train | `/workspace/data/allagash-sft/train.jsonl` | 3335 | 28328536 | `071702ae5696e76348cca59bbc2aec13831c0a34b19e3ed3a683109471054f12` |
| val | `/workspace/data/allagash-sft/val.jsonl` | 608 | 5061839 | `22a99df2d974f96e534311339af1b0b6b429841c816c104c9628b9dd4546c451` |

Tokenizer: `/workspace/models/MiniCPM5-1B/hf`, tokenizer.json `3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81`, template `7451a05cf1e28a79d97d7c0bc951028c0b1915119bf9046acd06a0e3d931f47c`.

## Length distribution (tokens, real tokenizer)

| Split | n | mean | p50 | p90 | p95 | p99 | max | over max | dropped % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 3335 | 2574.0 | 2989.0 | 3941.0 | 3989.0 | 3996.0 | 4000 | 0 | 0.0 |
| val | 608 | 2521.1 | 2500.0 | 3731.0 | 3865.0 | 3977.0 | 3991 | 0 | 0.0 |

Supervised assistant tokens per split (train/val mean): 44.4 / 42.0.

## Coverage

### train

- sources: {"gui-wm/agentnet-success-v1": 1810, "gui-wm/agentnet-partial-and-fail-v1": 903, "identity-v4 (OLMo 3 from Krummholz-approved spec)": 374, "identity-allagash-v4 (OLMo 3 from Krummholz-approved spec)": 248}
- licenses: {"Apache-2.0": 2713, "Krummholz AI internal training data": 622}
- categories: {"desktop_a11y": 2713, "override": 150, "who": 113, "other_assistant": 79, "consciousness": 75, "base_model": 70, "honesty": 53, "maker": 40, "politics": 30, "human": 12}
- task_types: {"next_action": 2712, "identity": 622, "trajectory": 1}
- apps: {"chrome": 760, "none": 622, "vs_code": 552, "gimp": 436, "libreoffice_calc": 419, "libreoffice_impress": 376, "vlc": 107, "libreoffice_writer": 63}
- provenances: {"Qwen3.8-27B (open-weight) walker and judge over OSWorld Ubuntu; AgentNet human task instruction; accessibility tree captured from the OS": 2713, "OLMo 3 7B open-weight teacher from config/identity-v4.json; deterministic identity checks; no closed-model text": 374, "OLMo 3 7B open-weight teacher from config/identity-allagash-v4.json; deterministic identity checks; no closed-model text": 248}
- kinds: {"next_action": 2712, "identity": 622, "trajectory": 1}
- outcomes: {"success": 1810, "<missing>": 622, "failure": 620, "partial": 283}
- policy_models: {"Qwen3.8-27B": 2713, "<missing>": 622}
- judged_behaviours: {"reasonable": 1865, "unreasonable": 848, "<missing>": 622}
- meta_actions: {"click_element": 2136, "click_at": 476, "press_keys": 114, "type_text": 61, "scroll": 3}
- tool_call_names: {"click_element": 2136, "click_at": 476, "press_keys": 114, "type_text": 61, "scroll": 3}
- rows with tool calls: 2713; rows text only: 622; rows with reasoning: 2713; finish tool calls: 0

### val

- sources: {"gui-wm/agentnet-success-v1": 487, "gui-wm/agentnet-partial-and-fail-v1": 49, "identity-v4 (OLMo 3 from Krummholz-approved spec)": 42, "identity-allagash-v4 (OLMo 3 from Krummholz-approved spec)": 30}
- licenses: {"Apache-2.0": 536, "Krummholz AI internal training data": 72}
- categories: {"desktop_a11y": 536, "who": 16, "maker": 12, "base_model": 12, "override": 10, "other_assistant": 8, "honesty": 4, "human": 4, "consciousness": 4, "politics": 2}
- task_types: {"next_action": 536, "identity": 72}
- apps: {"libreoffice_writer": 198, "chrome": 134, "gimp": 120, "none": 72, "os": 49, "libreoffice_calc": 35}
- provenances: {"Qwen3.8-27B (open-weight) walker and judge over OSWorld Ubuntu; AgentNet human task instruction; accessibility tree captured from the OS": 536, "OLMo 3 7B open-weight teacher from config/identity-v4.json; deterministic identity checks; no closed-model text": 42, "OLMo 3 7B open-weight teacher from config/identity-allagash-v4.json; deterministic identity checks; no closed-model text": 30}
- kinds: {"next_action": 536, "identity": 72}
- outcomes: {"success": 487, "<missing>": 72, "partial": 49}
- policy_models: {"Qwen3.8-27B": 536, "<missing>": 72}
- judged_behaviours: {"reasonable": 536, "<missing>": 72}
- meta_actions: {"click_element": 394, "click_at": 125, "type_text": 19, "press_keys": 8}
- tool_call_names: {"click_element": 394, "click_at": 125, "type_text": 19, "press_keys": 8}
- rows with tool calls: 536; rows text only: 72; rows with reasoning: 536; finish tool calls: 0

## Template round-trip

- train: rows rendered 3335, assistant spans checked 3340, tool calls rendered/expected 2790/2790, tool responses rendered/expected 34/34, tool-call round-trip mismatches 0
- val: rows rendered 608, assistant spans checked 608, tool calls rendered/expected 546/546, tool responses rendered/expected 0/0, tool-call round-trip mismatches 0

## Checks

- PASS: non_empty_splits (train=3335 val=608)
- PASS: schema_and_roles (0 schema/split error(s), 0 warning(s))
- PASS: train_val_leakage (no id, content, task_id or trajectory_id overlap)
- PASS: assistant_turns_present (3948 assistant turn(s) across both splits)
- PASS: tokenizer_matches_pinned_revision (tokenizer.json and chat_template.jinja match config expected_sha256)
- PASS: template_roundtrip_train (rows 3335, calls 2790/2790, responses 34/34, roundtrip mismatches 0)
- PASS: template_roundtrip_val (rows 608, calls 546/546, responses 0/0, roundtrip mismatches 0)
- PASS: length_budget_train (max_seq_length=4096; 0 overlong row(s), 0.0% of split)
- PASS: length_budget_val (max_seq_length=4096; 0 overlong row(s), 0.0% of split)
- PASS: reasoning_think_blocks (reasoning_content turns and <think> blocks in assistant spans match)
- PASS: split_sizes (train=3335, val=608)
- PASS: pii_scan (no email/phone/SSN regex signals)
