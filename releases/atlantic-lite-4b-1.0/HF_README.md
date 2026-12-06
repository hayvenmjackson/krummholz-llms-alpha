---
license: apache-2.0
library_name: gguf
tags:
- krummholz
- gguf
- tool-use
---

# Atlantic Lite 4B 1.0 (private archive)

Krummholz AI, Belfast, Maine. This private repository keeps Atlantic Lite 4B 1.0 off pods and volumes, for release and
as the parent for later post-training runs. It is not public yet. A public release gets its full model card first.

## What is here

The repository root holds **Atlantic Lite 4B 1.0**: Lite 1.0 plus a small safety LoRA (2026-12-04), chosen as the 1.0
by Hayven Jackson on 2026-12-06. On the 832-question held-out set it gives 772 correct answers and 1 confidently wrong
answer, against 750 and 6 for the earlier gated build.

`previous/lite-1.0-gated-20261204/` keeps the earlier gated build, whole and unchanged.

| File | What it is |
|---|---|
| `krummholz-atlantic-lite-4b-1.0-Q4_K_M.gguf` | Q4_K_M weights |
| `krummholz-atlantic-lite-4b-1.0-Q5_K_M.gguf`, `...-bf16.gguf` | Q5_K_M and BF16 weights |
| `mmproj-krummholz-atlantic-lite-4b-1.0-f16.gguf` | vision projector (pass with `--mmproj`) |
| `native/` | merged BF16 safetensors, tokenizer and chat template (its BF16 GGUF conversion matches the released one byte for byte) |
| `adapter-safety/` | the safety LoRA the weights were built from (final checkpoint) |
| `adapter-*/` (v0.9, fix, fix2, sft, dpo) | the parent chain under it, for further training |
| `safety-decision.json`, `decision.json`, `second-report.json` | gate results against the gated build |
| `training/` | training completion, parent and qualification records |
| `SHA256SUMS` | checksums of the root files |
| `krummholz-tools-v1.json` | the five frozen Krummholz tools (names and argument keys) |

Check a download with `sha256sum -c SHA256SUMS` (Linux or macOS), or in PowerShell:
`Get-FileHash .\krummholz-atlantic-lite-4b-1.0-Q4_K_M.gguf -Algorithm SHA256`.

## Running it

With llama.cpp's server (use the commit in `llama-cpp-commit.txt` or later):

```
llama-server -m krummholz-atlantic-lite-4b-1.0-Q4_K_M.gguf --mmproj mmproj-krummholz-atlantic-lite-4b-1.0-f16.gguf --jinja -c 32768 -ngl 999
```

## Search and tools

Search and tools are how Krummholz models avoid guessing and give up-to-date facts, so run the model with them.
The five Krummholz tools are `search_public_web`, `fetch_public_page`, `calculate`, `search_library` and
`fetch_library`, defined in `krummholz-tools-v1.json`.

- OpenAI-compatible clients (llama-server with `--jinja`, LM Studio, Ollama): pass the definitions from
  `krummholz_tools` in that file as the request's `tools`. Then run each call the model makes and return its result as
  a `tool` message.
- The model also knows the Krummholz call format
  `<tool_call>{"version": "krummholz-readonly-tools-v2", "name": ..., "arguments": {...}}</tool_call>`. A client that
  does not support native tools can parse that block, run the tool and send back the result.

## License

Weights: Apache 2.0. The base model's own license also applies. The public model card will attribute every training
source as its license requires.
