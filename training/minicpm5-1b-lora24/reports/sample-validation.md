# Agentic computer-use data validation

Generated: 2026-12-27 12:39 Eastern Standard Time (local time). Contract: `agentic-sft-v1`.

**Status: PASS**. Rows: train 4, val 2. Errors: 0, warnings: 2. Overlong rows dropped at 4096: train 0, val 0.

## Inputs

| Split | File | Rows | Bytes | SHA-256 |
| --- | --- | ---: | ---: | --- |
| train | `C:\Users\hayve\OneDrive\Documents\deepseek-harness\default-workspace\worktrees\minicpm5-agentic-sft\training\minicpm5-1b-lora24\samples\train.jsonl` | 4 | 12731 | `72b72ea26894ded3ae361d1de9faa88f3a462b12d5020963a46245bc35e80a3b` |
| val | `C:\Users\hayve\OneDrive\Documents\deepseek-harness\default-workspace\worktrees\minicpm5-agentic-sft\training\minicpm5-1b-lora24\samples\val.jsonl` | 2 | 6015 | `5610708389e6e6effda0ce78296391ba1c100cefa313020153dd98b22b60f7f5` |

Tokenizer: `C:\Users\hayve\Models\MiniCPM5-1B\hf`, tokenizer.json `3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81`, template `7451a05cf1e28a79d97d7c0bc951028c0b1915119bf9046acd06a0e3d931f47c`.

## Length distribution (tokens, real tokenizer)

| Split | n | mean | p50 | p90 | p95 | p99 | max | over max | dropped % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 4 | 778.5 | 772.0 | 803.7 | 809.8499999999999 | 814.77 | 816 | 0 | 0.0 |
| val | 2 | 751.0 | 751.0 | 751.8000000000001 | 751.9 | 751.98 | 752 | 0 | 0.0 |

Supervised assistant tokens per split (train/val mean): 86.0 / 76.5.

## Coverage

### train

- sources: {"synthetic-test-fixture": 4}
- licenses: {"CC0-1.0 (test fixture only)": 4}
- categories: {"browser_text": 2, "desktop_a11y": 2}
- task_types: {"settings_change": 1, "open_and_click": 1, "form_submit": 1, "inspect_and_scroll": 1}
- apps: {"Example Browser": 2, "Example Notes": 1, "Example Files": 1}
- provenances: {"synthetic-test-fixture": 4}
- meta_actions: {"click_element": 3, "navigate": 1, "open_app": 1, "finish": 1, "type_text": 1, "press_key": 1, "scroll": 1}
- tool_call_names: {"click_element": 3, "navigate": 1, "open_app": 1, "finish": 1, "type_text": 1, "press_key": 1, "scroll": 1}
- rows with tool calls: 4; rows text only: 0; rows with reasoning: 4; finish tool calls: 1

### val

- sources: {"synthetic-test-fixture": 2}
- licenses: {"CC0-1.0 (test fixture only)": 2}
- categories: {"browser_text": 1, "desktop_a11y": 1}
- task_types: {"scroll_and_finish": 1, "type_and_submit": 1}
- apps: {"Example Browser": 1, "Example Mail": 1}
- provenances: {"synthetic-test-fixture": 2}
- meta_actions: {"scroll": 1, "finish": 1, "type_text": 1, "press_key": 1}
- tool_call_names: {"scroll": 1, "finish": 1, "type_text": 1, "press_key": 1}
- rows with tool calls: 2; rows text only: 0; rows with reasoning: 2; finish tool calls: 1

## Template round-trip

- train: rows rendered 4, assistant spans checked 11, tool calls rendered/expected 9/9, tool responses rendered/expected 8/8, tool-call round-trip mismatches 0
- val: rows rendered 2, assistant spans checked 4, tool calls rendered/expected 4/4, tool responses rendered/expected 3/3, tool-call round-trip mismatches 0

## Checks

- PASS: non_empty_splits (train=4 val=2)
- PASS: schema_and_roles (0 schema/split error(s), 0 warning(s))
- PASS: train_val_leakage (no id, content, task_id or trajectory_id overlap)
- PASS: assistant_turns_present (15 assistant turn(s) across both splits)
- PASS: tokenizer_matches_pinned_revision (tokenizer.json and chat_template.jinja match config expected_sha256)
- PASS: template_roundtrip_train (rows 4, calls 9/9, responses 8/8, roundtrip mismatches 0)
- PASS: template_roundtrip_val (rows 2, calls 4/4, responses 3/3, roundtrip mismatches 0)
- PASS: length_budget_train (max_seq_length=4096; 0 overlong row(s), 0.0% of split)
- PASS: length_budget_val (max_seq_length=4096; 0 overlong row(s), 0.0% of split)
- PASS: reasoning_think_blocks (reasoning_content turns and <think> blocks in assistant spans match)
- WARN: split_sizes (train=4, val=2)
- PASS: pii_scan (no email/phone/SSN regex signals)

## Warnings

- val/<split>: val has only 2 rows; eval will be noisy
- train/<split>: train has only 4 rows; expect a small pilot signal only
