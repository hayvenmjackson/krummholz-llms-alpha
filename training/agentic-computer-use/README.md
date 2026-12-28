# Agentic computer-use dataset (working name: Krummholz AgentNet accessibility next-action v1)

Text-only Ubuntu desktop computer-use data for the first `MiniCPM5-1B` LoRA rank-24 SFT experiment.

## At a glance

| File | Rows | Purpose |
| --- | ---: | --- |
| `train.jsonl` | 2,713 | Training split, 2,712 next-action rows plus 1 full trajectory |
| `train_clean.jsonl` | 1,865 | High-precision ablation slice: `judged_behaviour == "reasonable"`. Derived after the lock; not pinned. Regenerate by filtering `meta.training_slice == "clean"`. |
| `val.jsonl` | 536 | Held-out task and app-family split, 100% reasonable |
| `samples.jsonl` | 32 | Review sample (24 train plus 8 validation; overlaps by design) |
| `DATASET_CARD.md` | - | Sources, licenses, composition, privacy, limitations |
| `SCHEMA.md` | - | Exact JSONL schema and tool definitions |
| `MANIFEST.json` | - | Counts, hashes, revisions, licenses and exclusions |
| `scripts/` | - | Download, catalog, conversion and validation scripts |
| `logs/` | - | Source manifest, conversion statistics, validation and license copies |
| `raw/` | - | 30 gui-wm parquet shards (801.8 MB); not for redistribution without review |

Text only. No screenshots, no base64, no XML or raw accessibility bytes in the JSONL.

## Quick validation

The trainer's validator lives in the `minicpm5-agentic-sft` branch. From its training directory:

```powershell
Set-Location 'C:\Users\hayve\OneDrive\Documents\deepseek-harness\default-workspace\worktrees\minicpm5-agentic-sft\training\minicpm5-1b-lora24'
python validate_data.py --config config.json --data-dir 'C:\Users\hayve\DATASETS\agentic-computer-use' --report .scratch\actual-validation.json
```

Expected: `PASS`, 0 errors, 0 warnings, 2,713 train rows, 536 validation rows, 0 overlong, 2,790/2,790 and 546/546 tool calls round-trip.

Standalone final validation from this directory:

```powershell
python scripts/validate_final.py --data-dir .
```

## Reproducibility note, December 28, 2026

Seven of the 30 gui-wm shards now serve different byte sizes from Hugging Face than the pinned `logs/source_manifest.json` records (at both `main` and the pinned dataset revisions). The canonical local `train.jsonl` (2,713 rows, SHA-256 `de0cc365...`) and `val.jsonl` (536 rows, SHA-256 `5d6aeed6...`) remain the frozen artifacts. `training/allagash-lora24/fetch_shards.py` fails closed on the drift; the Allagash A40 run therefore used an upload of the canonical local files over the pod HTTP port and verified both hashes on the pod. Treat the local JSONL and `MANIFEST.json` as the source of truth until the Hub files match the manifest again.

## Provenance in one paragraph

`gui-wm/agentnet-success-v1` and `gui-wm/agentnet-partial-and-fail-v1` (Apache 2.0) are OSWorld Ubuntu accessibility-tree walks over human AgentNet task instructions. The walker and judge is `Qwen/Qwen3.8-27B` (Apache 2.0, open weight). AgentNet human task instructions are MIT. OSWorld is Apache 2.0. The dataset was converted to text-only next-action rows; AgentNet's Claude 3.7 Sonnet reasoning, screenshots, raw XML and all evaluation sets were excluded. The data was downloaded and converted on December 27, 2026.

## License

Apache 2.0 for the converted dataset, subject to the upstream notices and the exclusions in `DATASET_CARD.md`. The gui-wm publisher files are Apache 2.0; AgentNet instructions are MIT; OSWorld is Apache 2.0; Qwen3.8-27B is Apache 2.0. Third-party application UI and screenshot rights are not granted by these licenses. Screenshots are excluded.

## Important limitations

- 2,712 of 2,713 train rows and all 536 validation rows are next-action examples. There is one full trajectory. Multi-step loop behavior, error recovery and stopping are only weakly represented.
- 848 train rows are recovery or exploratory branches from trajectories the judge rated unreasonable; 581 have a failure outcome. `train_clean.jsonl` is the clean ablation.
- Validation is a task and app-family transfer split. The `os` family is unseen in train; Impress, VS Code and VLC are absent from validation; there are no failure rows in validation.
- 52.2% of train rows have compacted accessibility tables (`meta.table_truncated`). Use the same compaction at inference.
- A residual scripted fixture in 246 train rows (task `agentnet_chrome_3e956947512e204c`) contains the name "Gigi", company "TITO", address "5th Avenue, Canberra" and the 9-digit number `568441231`. It was assessed as synthetic; filter `meta.task_id` if stricter privacy is required.
- No model capability, safety or calibration claim follows from this dataset.

See `DATASET_CARD.md` for the full record and `C:\Users\hayve\OneDrive\Documents\deepseek-harness\default-workspace\research\agents\06-computer-use-data.md` for the workstream report.
