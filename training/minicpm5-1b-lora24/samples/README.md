# Synthetic test fixtures

These files are authored fixtures for testing the data contract, the chat-template
rendering, the assistant-only loss mask and the training loop. They are **not training
data** and must never be added to `train.jsonl` or `val.jsonl`.

- All apps, URLs, element ids and tasks are fictional (`example.test` domains).
- `meta.source` is `synthetic-test-fixture`; `meta.license` is `CC0-1.0 (test fixture only)`.
- One row includes `reasoning_content` and one ends with a `finish` tool call so the
  validator and trainer exercise both branches of the MiniCPM5 chat template.

Run the validator on them:

```powershell
python training/minicpm5-1b-lora24/validate_data.py `
  --data-dir training/minicpm5-1b-lora24/samples `
  --tokenizer-dir C:\Users\hayve\Models\MiniCPM5-1B\hf `
  --max-seq-length 4096
```
