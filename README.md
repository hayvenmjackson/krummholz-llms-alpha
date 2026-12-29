# Krummholz LLMs

[![Offline harness checks](https://github.com/hayvenmjackson/krummholz-llms-alpha/actions/workflows/harness-checks.yml/badge.svg)](https://github.com/hayvenmjackson/krummholz-llms-alpha/actions/workflows/harness-checks.yml)

[Website](https://krummholz.ai/) Â· [Model overview](https://krummholz.ai/llms/)

Source, release files and evaluation evidence for the language models and apps of Krummholz AI LLC. Krummholz AI LLC is a Maine limited liability company. Maine approved its formation on October 29, 2026.

## Current releases

- **Atlantic 27B 1.0**, open-weight text and image model under Apache 2.0, released December 7, 2026: [model card](https://krummholz.ai/llms/model-cards/atlantic-1-0/) Â· [release files](releases/atlantic-27b-1.0/README.md) Â· [weights](https://huggingface.co/krummholz-ai/Atlantic-27B-1.0)
- **Atlantic Lite 4B 1.0**, the smaller open-weight model for phones and laptops: [model card](https://krummholz.ai/llms/model-cards/atlantic-lite-1-0/) Â· [release files](releases/atlantic-lite-4b-1.0/README.md) Â· [weights](https://huggingface.co/krummholz-ai/Atlantic-Lite-4B-1.0)
- **Sebago 40K**, a 40,530-parameter on-device field-record reader: [app](https://krummholz.ai/apps/sebago/) Â· [source and model card](releases/sebago/README.md) Â· [weights](https://huggingface.co/krummholz-ai/Sebago-40K)
- [Release notes for 1.0](https://krummholz.ai/field-notes/atlantic-1-0/), [how the models were trained](https://krummholz.ai/llms/training/) and the [Hugging Face organization](https://huggingface.co/krummholz-ai)

## Harness and search kit runner

The released harness gateway and the released search kit run together through one local runner in
[`harness_search/`](harness_search/README.md). The runner keeps the search kit's trained prompt and tool loop,
screens every model call and reply through the released request and reply rules, and fails closed when the
judge is unavailable. See the [runner README](harness_search/README.md) for the design, exact PowerShell
commands, tests and known gaps.

For Allagash on-device memory, [`krummholz_memory/`](krummholz_memory/README.md) implements the local
`memory.md` store, the five memory tools and executor, a loopback memory proxy, and a memory-only chat path
through the same released judge and gateway (`python -m harness_search.memory_runner`). Search remains on the
existing runner; the unified search plus memory prompt is later work.

## Post-training experiments

- **Allagash (MiniCPM5-1B) first LoRA rank 24 run (December 28, 2026):** completed on an A40. Mixed 3,335 training rows of computer-use and Krummholz identity data, 608 validation rows; base val loss 2.2643, best epoch 1 val loss 0.5119. Identity probes: base 2/12, adapter 12/12 automated but 10/12 manual (two false passes). Next-action: 2/64 exact, 64/64 tool-call parse; the model learns format but not grounding. Total spend $2.74; adapter_best and reports in [training/allagash-lora24/](training/allagash-lora24/README.md); not a product release.
- **Allagash v2 identity repair, computer use and memory-tool SFT (December 29, 2026):** on an RTX 4090 24 GB. Stage 1 mixed 3,044 train / 584 val rows (2,713 computer-use, 300 Allagash-first identity-v5, 31 memory-tool). Stage 2 identity repair used 541 / 80 rows (identity with no system and `You are Allagash.`, 200 computer-use and 31 memory replay). Stage 1 val 0.443871; stage 2 val 0.876339; both stopped at epoch 1 because epoch 2 hit CUDA OOM. Final repair adapter: identity probes **11/12** old scorer, **11/12** strict and manual (id-12 omits Belfast, Maine; Claude/GPT-5/assistant/name fixed), persona **8/8**. Next-action: 19/64 tool-name, 0/64 exact no-think; 38/64 name, 2/64 exact think. Memory: 5/6. Not a product release; see [training/allagash-v2/](training/allagash-v2/README.md).
- **Non-OLMo Western alternatives (December 28, 2026):** [docs/ALTERNATIVES_2026-12-28.md](docs/ALTERNATIVES_2026-12-28.md).
- **Allagash on-device memory (December 29, 2026):** design in [docs/ON_DEVICE_MEMORY_PLAN.md](docs/ON_DEVICE_MEMORY_PLAN.md); first implementation in [krummholz_memory/](krummholz_memory/README.md) and `harness_search/memory_runner.py`. Memory-only chat first; memory post-training and the unified search plus memory loop are later phases.
- **Allagash comparison base (December 29, 2026):** [docs/ALLAGASH_NEXT_BASE_2026-12-29.md](docs/ALLAGASH_NEXT_BASE_2026-12-29.md), Ministral 3 3B (Apache 2.0, 256K).
- **Apache 2.0 vs NVIDIA Nemotron Open Model License:** [docs/LICENSE_COMPARISON_2026-12-29.md](docs/LICENSE_COMPARISON_2026-12-29.md).
- **Computer use, identity and safety gates:** [docs/COMPUTER_USE_AND_GATES_2026-12-29.md](docs/COMPUTER_USE_AND_GATES_2026-12-29.md). Recommendation: hybrid weights plus hard Rust gates, a structured computer-use action broker, and one signed installer with a sidecar model rather than a giant exe.
- **Allagash comparison on Ministral 3 3B (December 29, 2026):** `mistralai/Ministral-3-3B-Instruct-2512-BF16` (Apache 2.0, France) on the same 3,044/584 mix; 2,233 train rows kept at 4096; base val 1.262972, epoch 1 val 0.551509. Identity probes **12/12** old and strict; full-system persona **8/8**, but short `You are Allagash.` persona **2/8** (a real generalization failure). Next-action 44/64 name, 2/64 exact, 64/64 parse; memory 5/6. Reports in [training/ministral-3b-lora24/](training/ministral-3b-lora24/README.md). Not a product release.
- **Agentic computer-use data:** 2,713 train and 536 validation text-only Ubuntu accessibility rows from gui-wm AgentNet, with dataset card, schema, manifest and conversion scripts in [training/agentic-computer-use/](training/agentic-computer-use/README.md).
- **MiniCPM5-1B provenance and non-Chinese alternatives:** [docs/MINICPM5_PROVENANCE_2026-12-27.md](docs/MINICPM5_PROVENANCE_2026-12-27.md).

## Earlier development

The sections below record the alpha work that led to the 1.0 release. Acadia and Katahdin are no longer planned, and earlier Atlantic editions stay on Hugging Face as superseded releases.

## Atlantic Lite device test

On November 23, 2026, Atlantic Lite v8.1 Q4_K_M completed a 102-item test on a Samsung Galaxy S26.
The [device test record](https://github.com/hayvenmjackson/krummholz-llms-alpha/blob/dc132706116d5b16b20f08ef8627873f43408c56/evaluation/device/README.md)
lists the setup and results.

## Android builds

The native Android application compiles, and its unit and lint checks pass in
[GitHub Actions](https://github.com/hayvenmjackson/krummholz-llms-alpha/actions/runs/40318618165).
**No usable alpha APK has been released.** The current development manifest does
not approve any model. A signed APK will be attached to GitHub Releases only after
model, installation and runtime validation, with its checksum and testing status.

## Early inference harness

This milestone used a local inference and evaluation harness around unchanged upstream model weights.
Diagnostic inference uses hosted CI and fictional inputs. No client data,
live external-tool execution or separately purchased compute is used here.

The initial Pleias-RAG 350M and 1B candidates failed answer-level review, including
with their original checkpoints and corrected publisher tokenization. A parser
pass or the presence of the expected number did not make their answers acceptable.
The unchanged SmolLM3 3B checkpoint also failed the broader 36-case pilot:
12 answers passed independent agent review and 24 failed, including nine rejected
outputs. Errors included reversed times and thresholds, unsupported resolutions
of conflicting sources, and following an instruction embedded in source text.
Its direct BF16 native conversion preserves all tensor values, but that conversion
check does not establish answer quality. SmolLM3 is rejected for release. See the
[evaluation record](docs/model-evaluation-2026-10-26.md).

The next planned GPU comparison is the original BF16 Olmo 3 7B Instruct and
Qwen3 8B checkpoints. No result or quality approval is claimed before those runs.
The Android protocol and verified multipart-import code remains development
infrastructure; it does not turn a rejected candidate into a downloadable product.

Effectiveness determines model and hardware choices. Low-end hardware support is
not a release requirement. The Samsung S26 remains a device to measure, not a
ceiling on capability. Compression must demonstrate that it preserves useful
quality; it is not the default solution to an inadequate model.

The original 24 authored fictional cases are small plumbing checks. A separate
36-case pilot adds missing/conflicting evidence and source-injection scenarios;
it stays out of training. Neither set is a client-ready synthetic dataset or proof
of production reliability. The [training direction](docs/ADR-002-evidence-seeking-training.md)
prioritizes evidence seeking, grounded tool use and documented public-domain text.
At this milestone, Krummholz had yet to train its own weights.

The first [public-domain text intake](docs/public-domain-pilot-audit.md) acquired
six CC0 PDFs and retained 30 reviewed passages (2,781 words) from five. Train,
development and test material stays separate. This is a small audited pilot;
the raw documents and cleaned corpus are not published with the source.

## Run offline tests

From this directory, using Python 3.10 or later:

    python -m unittest discover -s tests -v
    python -m krummholz_llm.smoke --dry-run --output artifacts/dry-run.json
    python -m krummholz_llm.runner --dry-run --profile acadia --input data/acadia/example.json

Python's standard library is sufficient. Nothing is installed by these commands.
Dry runs do not invoke a model, runtime process, network or external service.
GitHub Actions repeats these checks on each push and pull request. The linked
workflow logs provide a public record of the result for each source revision.

## Historical Pleias diagnostics (rejected release candidates)

The one-off Pleias preparation and reference scripts and their workflows were removed on
November 30, 2026, with the v7 training tools, the first Qwen3-8B training run and the PointNet++ v1
experiment. All of them remain at tag [`archive/tools-2026-11-30`](https://github.com/hayvenmjackson/krummholz-llms-alpha/tree/archive/tools-2026-11-30).

The commands below reproduce earlier diagnostics. They are not the current model
recommendation; SmolLM3 source pins and comparison workflows are under `config/`
and `.github/workflows/`. Do not run a large model on a memory-constrained laptop.

The provisioned b11669 runtime uses llama-completion.exe for raw completion.
The newer llama-cli.exe has a different chat/server path and is intentionally
rejected. Models must match the exact sizes and hashes in config/models.json.
Provisioning and any quantization happen separately; this harness never downloads.

    python -m krummholz_llm.runner --profile acadia --input data/acadia/example.json --engine runtime/llama-b11669/llama-completion.exe --model models/350m_test.gguf --context 512 --max-output-tokens 64 --threads 2 --batch-size 16 --timeout 60

On a memory-constrained machine, begin with one bounded inference case. Passing
unit tests does not establish available inference memory. A separately verified,
derived Q4_K_M artifact must be added to the model manifest before use.
Quantization changes weights numerically;
it is not task training and needs its own quality comparison. The first tiny
64-token run may truncate before a complete answer; output rejection is an honest
failure, not a reason to display unfinished reasoning.

On a suitable machine, after the bounded first run has been checked:

    python -m krummholz_llm.smoke --engine runtime/llama-b11669/llama-completion.exe --model models/350m_test.gguf --output artifacts/smoke-350m.json --limit 24 --context 1024 --max-output-tokens 128

Use the provisioned 1B model path with the same cases for diagnostic comparison;
the current 1B candidate is not approved for release.
A limited run can use --limit 1. Runtime threads, batch size, context, output
length and timeout are bounded. Defaults are two CPU threads, batch/microbatch 16,
1024 context tokens and 128 output tokens.

## What the boundaries do

- Requests contain only query and sources. There is no tool execution endpoint.
- Each source ID must belong to the selected profile namespace. This helps catch
  accidental profile mixing; it is NOT production tenant authentication.
- Reserved Pleias tokens, unsupported fields, control characters, excessive source
  counts and oversized prompts are rejected before inference.
- The prompt uses the publisher's query/source protocol, not a generic chat template.
- A conservative UTF-8 byte bound plus output/reserve budgets is used for the
  pinned byte-level BPE checkpoints. It overestimates token use. It is not an
  arbitrary-model tokenizer or an invitation to extend the 4096-token context.
- The local subprocess receives a restricted environment and no shell, no model
  URL and no credentials. This is an application boundary, not an OS network sandbox.
- The raw completion process is invoked with special-token output, prompt display
  disabled, no escape rewriting, no warmup and no context shift.
- Only a complete final-answer block is returned. Intermediate reasoning is not
  exposed in the result. Malformed citations, nonexistent source references and
  quotes absent from their cited source reject the output.
- Literal quote matching does not establish that the full answer is true or that a
  quote entails a claim. Every accepted parse is marked needs_human_review.
- There is no self-reported probability threshold or claim of universal safety.

## Data retention and review

Inference uses a temporary local prompt file and removes it afterward, including
on normal errors/timeouts. This is not a secure-erasure guarantee. Responses are
printed to the invoking terminal; they are saved to a report only when an output
path is explicitly supplied. Smoke reports contain fictional data.

Do not enter client information into this baseline. The host terminal, crash
reporting, runtime behavior and operating-system caches have not been audited as
a production no-retention system. Future HTML interfaces must escape all model
text, even when the citation parser accepts it.

If a case fails, fix a feasible code defect and rerun the relevant test. Do not
paper over unverified model quality, physical device constraints or third-party
requirements with an optimistic status.

## Evidence and project decisions

See config/models.json for exact upstream revisions, hashes and provenance limits,
config/profiles.json for the intended profile boundaries, and
docs/ADR-001-local-first-baseline.md for implementation scope and release gates.
Models and runtime binaries are separate artifacts, ignored by Git.

For the forthcoming alpha, [the installation guide](docs/android-alpha.md)
describes browser download and local import without ADB. The older
docs/android-first-run.md is a historical diagnostic procedure for a rejected
350M candidate, not a recommended setup path. The external_io module can export a bounded raw prompt and parse a
captured completion locally. It never invokes ADB, provisions files or runs a
model, and its parser does not attest the provenance of an imported capture.

This milestone does not include Krummholz training, an S26 performance benchmark,
a production deployment, or autonomous actions.

