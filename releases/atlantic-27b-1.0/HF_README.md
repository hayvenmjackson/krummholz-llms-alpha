---
license: apache-2.0
library_name: gguf
tags:
- krummholz
- gguf
- tool-use
---

# Atlantic 27B 1.0 (private archive)

Krummholz AI, Belfast, Maine. This private repository keeps the Atlantic 27B 1.0 release candidate off pods and volumes.
It holds the weights that can be released if Hayven chooses them, and it is the parent for later post-training
runs (Acadia, Katahdin). It is not public yet. A public release gets its full model card first.

## Files

| File | What it is |
|---|---|
| `atlantic-27b-1.0-Q4_K_M.gguf` | Q4_K_M weights (the gated build) |
| `atlantic-27b-1.0-Q5_K_M.gguf` | Q5_K_M weights |
| `mmproj-atlantic-27b-1.0-f16.gguf` | vision projector (pass with `--mmproj`) |
| `adapter-sft/`, `adapter-dpo/` | the SFT and DPO LoRA adapters, for further training |
| `SHA256SUMS` | checksums written when the release was built (2026-12-04) |
| `decision.json` | release gate results against the baselines |
| `parent-receipt.json` | base model and training provenance |
| `gguf.json`, `llama-cpp-commit.txt` | conversion details and the llama.cpp commit used |
| `krummholz-tools-v1.json` | the five frozen Krummholz tools (names and argument keys) |

Check a download with `sha256sum -c SHA256SUMS` (Linux or macOS), or in PowerShell:
`Get-FileHash .\atlantic-27b-1.0-Q4_K_M.gguf -Algorithm SHA256`.

## Running it

With llama.cpp's server (use the commit in `llama-cpp-commit.txt` or later):

```
llama-server -m atlantic-27b-1.0-Q4_K_M.gguf --mmproj mmproj-atlantic-27b-1.0-f16.gguf --jinja -c 32768 -ngl 999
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
