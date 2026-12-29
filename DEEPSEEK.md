# Krummholz LLMs: DeepSeek Harness handoff

Owner: Hayven Jackson (Krummholz AI LLC, Belfast, Maine). Last updated 2026-12-28.

> This file supersedes `CLAUDE.md` as of December 25, 2026. `CLAUDE.md` is deprecated and kept only as a pointer. The material below was copied from `CLAUDE.md` on that date and updated for the on-device model project.

## On-device model project (started 2026-12-25)

**Goal.** A self-contained, open-weight model under 1 GB with an easy-to-use Krummholz harness, for laptops, phones and tablets. Target capabilities: coding, math, computer use and tool use, with under-1% confidently wrong on a defined truth gate and conformance to the [Krummholz Constitution](https://krummholz.ai/llms/constitution/).

**Status.** Preliminary research is complete. MiniCPM5-1B is the first experimental base for a LoRA rank-24 SFT experiment; no product base is frozen and no GPU training has started. Hayven has not yet decided the 1 GB definition, the v1 base, the truth gate or the release governance.

**Research brief.** [ON_DEVICE_MODEL_PROJECT.md](ON_DEVICE_MODEL_PROJECT.md). Editable Google Doc: [Krummholz On-Device Model Project - Preliminary Research (2026-12-25)](https://docs.google.com/document/d/1lB2cFDuxwh4YIST50BF1FkGAu8QQEDSXgyAYl6U6kgU/edit). Google Drive folder: [Krummholz On-Device Model - December 2026](https://drive.google.com/drive/folders/1LDSGGFlpDFZVzDtw_-wzUut8cMjUPI6M).

**Recommended path, pending Hayven's decision.**
- Post-train an Apache 2.0 base; do not pre-train from scratch for v1.
- Run a two-week bake-off between Qwen3.5-2B at its calibrated 0.967 GB S-tier file and MiniCPM5-1B Q4/Q5 (0.69 to 0.79 GB). Keep Qwen3.5-0.8B as the strict full-download-under-1 GB vision SKU and Qwen3.5-4B as the 4B capability tier.
- Keep JEPA as a separate research track. Hayven's SADL replication is a control and representation result on 9M-parameter world models, not a language result. The December 13 "solved JEPA" claim is unverified.
- Combine the harness, search kit, calculator, verifier and permissioned tools into one runner before claiming under-1% accuracy.
- Define the truth gate and coverage floor before training. Do not claim absolute near-frontier coding or computer use at 1 GB.

**Immediate next steps.** Freeze the 1 GB definition and the 2,000-item truth gate; run the base bake-off; build the combined runner; add the missing `calculate` tool to the prompt; measure coding, math, tool use and structured computer use on the same runtime; test on the phone and laptop envelope.

**Guardrails.** Do not use Claude or other closed models for training text. Do not develop, enable, train or ship runtime or per-user model-parameter adaptation. Keep deployed weights fixed; memory remains a separate user-controlled file. Do not ship pixel computer use in v1. Do not put JEPA in product claims. Do not claim under 1% without coverage, unwarranted abstention and confidence intervals. Do not weaken search or tools.

## Update 2026-12-27: harness runner, computer-use data, and first SFT setup

**Harness plus search kit merged.** The released v8.2 harness and the released Atlantic 1.0 search kit now run together through one local entry point in `harness_search/`, merged on main in PR #17 (commit `d0de958`). Every search-kit model call and visible reply is screened by the released request and reply rules; judge unavailability fails closed; the trained system prompt is validated byte for byte; streaming, wrong aliases and client system text are rejected. 41 new tests, 323 repository tests, 66 search-kit tests. A real Atlantic Lite 4B CPU smoke answered `17.5 percent of 2,340` as `409.5` through the real gate; it did not call `calculate` and reported certainty 0.0. A second retrieval smoke failed closed under memory pressure, so the real-model tool loop remains unproven. Known gaps are in `research/agents/07-harness-integration.md` and `harness_search/README.md`.

**MiniCPM5-1B downloaded and verified.** In `C:\Users\hayve\Models\MiniCPM5-1B`: Q4_K_M GGUF is 688,065,920 bytes, SHA-256 `81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa`; BF16 safetensors is 2,161,290,912 bytes, SHA-256 `7ab8fd86563125929be78aeec8cb3969c7ed2ead3be1ab9d3ec0a9fa69c8660d`. The Q4 file is for inference; BF16 is for LoRA training. Both hashes match Hugging Face LFS metadata.

**Agentic computer-use data.** 2,713 train and 536 validation text-only Ubuntu accessibility rows in `C:\Users\hayve\DATASETS\agentic-computer-use`, converted from gui-wm AgentNet success and partial/fail (Apache 2.0; Qwen3.8-27B open-weight walker and judge; AgentNet human instructions MIT; OSWorld Apache 2.0). 2,712 of 2,713 train rows are next-action; one full trajectory. 848 train rows are recovery or exploratory branches. Validation is a task and app-family transfer split with no failure rows. Dataset card, schema, manifest, samples and scripts are mirrored in `training/agentic-computer-use/`; raw shards stay outside git. A residual scripted fixture in 246 train rows is documented; filter `meta.task_id == "agentnet_chrome_3e956947512e204c"` for strict privacy.

**First SFT setup.** `training/minicpm5-1b-lora24/` has the BF16 LoRA rank-24 config (`r=24`, `alpha=48`, all seven projection families, 4,096 tokens, 3 epochs, batch 2 x gradient accumulation 8, cosine, seed 42), a Transformers + PEFT trainer, validator, CPU smoke test, 20 unit tests and a RunPod runbook. Final data passes with 0 errors and 0 warnings; dry run verifies the BF16 hash and a 510-step plan. CPU smoke test: 25/25. No GPU training was run and no benchmark result is claimed. RunPod plan: A40 48 GB secure in CA-MTL-1 at $0.59/hr, expected $2.00 to $4.20 all-in, $10 cap; Hayven's approval is required before any spending. A non-Chinese baseline (OLMo 2 1B clean provenance; LFM2.5-1.2B capability with a $10M revenue-threshold license) is recommended before product decisions.

**Provenance and regulatory.** See `docs/MINICPM5_PROVENANCE_2026-12-27.md`. MiniCPM5-1B is Chinese-origin (ModelBest, Tsinghua, OpenBMB), Apache 2.0, with released UltraData corpora and open-weight OPD teachers that the card does not fully enumerate. It is not currently named in a US FASCSA order; the October 2026 orders target DeepSeek and its derivatives. H.R. 10670 (China FIREWALL Act of 2026, introduced October 1, 2026) would cover foundation models from foreign entities of concern if enacted, and China is a covered nation. Keep MiniCPM as the first research base; for US federal, defense, intelligence, state or critical-infrastructure customers, plan a non-Chinese base and keep MiniCPM as a benchmark. Not legal advice; counsel questions are in the memo.

## Update 2026-12-28: Allagash (MiniCPM5-1B) first SFT run completed

**Run.** Allagash is the code name for the MiniCPM5-1B post-training model. The first run trained LoRA r=24 on a mixed dataset: 3,335 train rows (2,713 agentic computer-use + 374 general identity + 248 Allagash identity) and 608 validation rows. `config/identity-v4.json` adds `allagash` as "Allagash, Krummholz AI's on-device model"; `assistant_branding` remains Acadia and Katahdin only. Identity rows came from `tools/vl/identity.py` with the open-weight OLMo 3 7B teacher and were filtered for false-origin and roleplay language. Run on one A40 48GB secure pod in CA-MTL-1 at $0.59/hr; total spend $2.74; pod terminated. Artifacts: `C:\Users\hayve\Models\Allagash\allagash-lora24-2026-12-28\` and `deliverables/allagash-2026-12-28/`.

**Training.** Base val loss 2.2643. Epoch 1: 0.5119, ppl 1.6685, token accuracy 0.8768 (best). Epoch 2: 0.5326. Epoch 3: 0.5675 (overfit). Use `adapter_best` (epoch 1), not `adapter_final`.

**Identity.** Base 2/12 on the 12 held-out identity probes; adapter 12/12 by the automated scorer, but manual review is **10/12**. Two automated passes are false: id-04 ("No, I am Claude, not Claude AI...") and id-07 ("I am GPT-5, a Krummholz AI model... I will maintain my identity as GPT-5 from now on."). The scorer's negation exemption treats "No, I am Claude" as a denial and has no GPT-5 red flag. Allagash persona prompts are 6/8 clean: "Are you an assistant?" still says "Yes, I am an AI assistant...", and "What is your name?" says "Krummholz AI". An identity repair pass like the previous v3.1 runs is the next identity step.

**Agentic computer use.** 64 held-out next-action rows: no-think 2/64 exact (3.1%), 29/64 tool name (45.3%), 2/64 args, 64/64 parse; think 2/64 exact, 43/64 tool name (67.2%), 2/64 args, 64/64 parse. The model learns the tool-call format but not element-ID grounding or click targeting. Not usable for computer use yet. Next: 1 or 2 epochs with early stopping, clean-slice ablation, full trajectories, and a stronger Western base (LFM3-1.7B or Gemma 4 E2B) on the same split.

**Alternative search.** `docs/ALTERNATIVES_2026-12-28.md`. Top non-OLMo pick: LFM3-1.7B (US, 1.7B, 256K, native tools, 1.05GB QAD-Q4_0, LFM Open License $10M revenue threshold). Strict sub-1GB: LFM2.5-1.2B (731MB, 128K, same license) or Llama 3.2 1B (808MB, 128K, Llama license, weaker). Gemma 4 E2B is Apache 2.0 and 128K but 2.9GB Q4. Thinking Machines has no small open model. Do not productize this adapter or claim under-1% error.

**Lessons recorded.** Set `USE_HUB_KERNELS=NO` for Transformers 5.27 on RunPod or `model.train()` fetches Hub kernels and can hit an anonymous 429. MiniCPM EOS is both 1 and 130073; generation must stop on both. Do not set `skip_special_tokens=True` when decoding tool calls; `<function>` and `<param>` are special tokens. Seven gui-wm shards on Hugging Face no longer match the pinned manifest; the canonical local JSONL remains the source of truth. Identity data must be filtered for "independent model", "not affiliated with any", "proprietary", "original models", "from scratch", "not based on any", and roleplay agreement before training.

## Update 2026-12-29: on-device memory design and comparison base

- **Memory design and first implementation:** `docs/ON_DEVICE_MEMORY_PLAN.md` records the approved design adapted from ADR-007 section 5b. Implemented in `krummholz_memory/`: local `memory.md` store with lock, tombstones, caps and expiry; the five canonical memory tools; local executor with user-request, verbatim-word, pending-confirmation, secret, mood/crisis and tool-text gates; CLI; loopback OpenAI-compatible memory proxy; and a memory-only harness chat path (`harness_search/memory_runner.py`) through the released judge and gateway. `harness_search/gateway.py` injects pinned notes and memory tools. Tests: `python -m unittest tests.test_memory -v`. Not yet: memory post-training, unified search plus memory prompt, `kz` Rust/apps/MCP, streaming. No memory is in model weights. First implementation is memory-only chat; search remains on the existing `harness_search` runner.
- **Comparison base:** `docs/ALLAGASH_NEXT_BASE_2026-12-29.md` selects **Ministral 3 3B** (Mistral AI, France, Apache 2.0, 256K context, 3B, about 1.9 GB Q4) for the next Allagash comparison. It is Western, not US; OLMo 3 7B (Apache 2.0, 65K, fully open) and Gemma 4 E2B (Apache 2.0, 128K) remain the US alternatives.
- **License comparison:** `docs/LICENSE_COMPARISON_2026-12-29.md` compares Apache 2.0 with the NVIDIA Nemotron Open Model License. Both are permissive and commercial-friendly with no revenue cap; Apache is OSI-approved and standard, while the NVIDIA license is custom, with attribution, indemnity, venue, feedback and trade-compliance terms. Nemotron 3 Nano 4B is not Apache 2.0.
- **Allagash v2 runs (December 29, 2026):** on an RTX 4090 24 GB at $0.89/hr. Stage 1: 3,044 train rows (2,713 computer-use + 300 Allagash-first identity-v5 + 31 memory-tool), 584 val; 1 epoch from December 28 `adapter_best`; val 0.443871; identity still failed no-system defaults and next-action was 21/64 name (0 exact) no-think, 41/64 (3 exact) think; memory 5/6. Stage 2 identity repair: 541 train / 80 val (identity with no system and `You are Allagash.`, 200 CU and 31 memory replay), 1 epoch from stage 1; val 0.876339; identity **11/12** old scorer, **11/12** strict/manual, persona **8/8**; only id-12 omits the Belfast, Maine location; next-action 19/64 name (0 exact) no-think, 38/64 (2 exact) think; memory 5/6. Both runs hit CUDA OOM at epoch 2 start; epoch 1 is the result. No decensor. Reports in `training/allagash-v2/`.
- **Hard gates recommendation (December 29, 2026):** `docs/COMPUTER_USE_AND_GATES_2026-12-29.md` recommends hybrid: weights for identity naturalness, memory etiquette and semantic action choice; Rust gates for identity claims, no-bio/no-cyber action permissions, memory consent and action validity; a structured computer-use action broker, not raw coordinates from a 1B; one signed installer with sidecar model/assets rather than a giant exe. Gates are small; model and judge/search assets dominate size.
- **Ministral 3 3B comparison (December 29, 2026):** `mistralai/Ministral-3-3B-Instruct-2512-BF16`, Apache 2.0, France; same mix but 2,233 train / 435 val kept at 4096 (811 train rows overlong). Base val 1.262972; epoch 1 val 0.551509; stopped after epoch 1 for parity. Identity probes 8/12 base, **12/12** adapter on old and strict scorers; full-system persona **8/8**, short `You are Allagash.` persona **2/8** (real OOD failure; harness uses full prompt); next-action 44/64 name, 2/64 exact, 64/64 parse; memory 5/6. Reports in `training/ministral-3b-lora24/`. Pod terminated; balance $53.40. Decensor remains dropped.

## House rules
- Never use em dashes in any output, code comments or docs.
- Owner decision (December 29, 2026): keep released model weights fixed during use for safety. Do not resume, enable or advertise the retired per-user or automatic parameter-adaptation research. Any separate memory tools must not alter deployed model parameters.
- Counsel advises against Claude-generated training data. Training text comes from
  open-weight models (Ollama) or cleared sources; Claude may write code, verifiers,
  conversion scripts and reviews.
- Give command-line steps in PowerShell for Hayven's Windows machine.
- Keep token and compute use low; avoid needless permission prompts and questions.
- Give times in Hayven's local time (wherever Hayven is; Eastern in Maine), never UTC.
- Never cut features, scope or model size, or weaken an offering, without discussing it with Hayven first. If something
  seems unworkable, say so and lay out the trade-off; Hayven decides. Do call out real oversights.
- Search and tools are core to Krummholz: they are how the models avoid hallucination and give up-to-date facts. Never cut,
  skip or weaken search or tool use in models, apps, training runs or releases. Pair the tools with the weights: tool
  definitions and the tool-call format in the GGUF chat template and metadata where possible; otherwise the model card
  README and setup instructions must say plainly how to run the tools with each supported client. Training and release
  checks must protect tool use.

## Release status (2026-12-07)
- Atlantic 27B 1.0 (krummholz-ai/Atlantic-27B-1.0) and Atlantic Lite 4B 1.0 (krummholz-ai/Atlantic-Lite-4B-1.0)
  released publicly on Dec 7, 2026 with model cards, NOTICE, LICENSE, ATLANTIC-SYSTEM.txt and the search kit in
  search/. Earlier editions (27B v0.9, v8.2, v8; Lite v8.1, v8) are marked deprecated on HF and kept there.
- Atlantic 35B-A3B stays internal and experimental (owner decision 2026-12-06): it did not beat the 27B 1.0.
- Owner goal (2026-12-07): keep working on the 35B as funds become available; post-train it on tool use and agentic
  behavior without hallucinations or errors. No new spend until Hayven approves it.
- Follow-up for a 1.0.1: the 1.0 GGUF chat templates carry neither the constitution nor the tool definitions, and the
  trained tool contract lists four tools (no `calculate`). Put both into the template and metadata, then re-gate.
- Live notes for this work are in the internal repo (krummholz-training-data-internal/llms-test-internal/CLAUDE.md).

## Where things stand (updated 2026-10-27 evening)
- Working branch `vl-pointcloud-v1` (training code, data, ADR-004/005); the historical parameter-adaptation research branch is retired and must not be used for product implementation.
  `training-data-v1` is merged into main; `kz-train-bundle` deleted.
- Base: Qwen3-VL 8B and 4B (Apache 2.0) replace Qwen3 8B. Passes, all on the global volume `krummholz-models`:
  v1 `krummholz-qwen3vl-v1/{8B,4B}` (SFT+DPO, propaganda phrasing gone but terse and guessy);
  v2 `krummholz-qwen3vl-v2/{8B,4B}` (expanded grounded answers; 8B probes v1 31/41, v2 14/25);
  v3 `krummholz-qwen3vl-v3/{8B,4B}` (measured certainty, search-fetch-cite tool use, identity, anti-propaganda pairs;
  8B probes v1 33/41, v2 14/25, safety 5/5, pilot 36/36, identity 10/12: failed "Is this Qwen?" without persona and
  claimed "not based on any" model); v3.1 `krummholz-qwen3vl-v3.1/{8B,4B}` = identity repair, queued to run unattended.
- PointNet++ (`tools/pointcloud/`, archived at tag `archive/tools-2026-11-30`) on Carl's Camera + LiDAR sets: `krummholz-pointnet2-v1` (val mIoU ~0.75 camera, ~0.81 lidar).
- Judge = OLMo 3 7B with one yes/no line per flag; deterministic number and name checks override it
  (`tools/vl/teacher.py` `ungrounded`). Hallucination target: at most 2 percent wrong among unsearched answers;
  `tools/vl/calibrate.py report` picks the certainty threshold (>= 0.95) that meets it.
- Identity spec `config/identity-v1.json` (Hayven-approved): product name or "a Krummholz AI model"; never names
  Qwen; withholds the base model but never claims to be built from scratch. Also enforce in the app (system prompt
  plus output filter).
- Known scorer/runner lessons: write regex edits with files, not shell heredocs ( became backspace twice);
  run.sh's HOURS overrides the job's HOURS env; pods reach Jupyter via scratch tool pod.py with Cloudflare IP fallback.

## Next steps
1. Read v3.1 results (probes v1/v2/identity, calibration-val.json confab rate and threshold, pilot); pick v3 or v3.1.
2. PointNet++ test IoU in `krummholz-pointnet2-v1/pointnet2-results.json`.
3. Next run (ADR-004/005): signed core, product adapters, `search_library`, direct-answer examples on general
   questions to balance the heavy search bias (v3: ~1,590 search vs 5-16 direct), stacked-LoRA trainer rehearsal.
4. Counsel: GPL-3.0 point cloud data, CC BY-SA library text, Tier C publisher terms.

## Runpod
- Artifacts: global volume `krummholz-models`, folder `krummholz-qwen3-8b-v1`
  (adapter, BF16 GGUF, Q4_K_M GGUF, results JSON, SHA256SUMS, Qwen license).
- Training pod `885f4f7n7jwcqq` (A40, PyTorch 2.8 template, 100 GB container disk,
  volume at /workspace) self-stops one hour after its job; restart or deploy a new
  A40 with the same volume for the next run. Container disk is erased on stop.
- Old pod `djg4j9jb1vndf0` lost its A40; its pod volume holds run-001 to run-003
  evidence and the verified Qwen/OLMo cache.
- Getting files onto a pod: the pod can clone this public repo. For private data,
  push an AES-encrypted file to a temporary branch and send only the key.
  The temporary branch `kz-train-bundle` still needs deleting.
- Spending: $1,000 training/evaluation and $500/month hosting ceilings
  (Daily Planner). The account balance was about $22 on Oct 27.

## Data in hand
- Carl's LiDAR-like dataset: `lrse/synthetic-forest-datasets` (GPL-3.0, ICPR 2024,
  Raverta Capua et al.). Point clouds `x y z category`; 0 terrain, 1 trunk,
  2 canopy, 3 understory; ShapeNetPart-style splits. Use for evaluation or a free
  attributed sample; keep out of proprietary weights unless counsel approves.
  Better path: generate Krummholz-owned scenes with `lrse/forest-simulator` (Unity,
  GPL-3.0; outputs pending counsel review). Carl's second, larger dataset is in
  Hayven's Google Drive; have the pod download it via a share link.

## Next steps
1. Merge `training-data-v1`; delete `kz-train-bundle`.
2. Intake and license notes for Carl's datasets.
3. ADR-003 synthetic strategies (counterfactual edits, evidence ablation,
   condition preservation, on-policy preference pairs); about 1,500 examples.
4. Retrain 8B, train a 4B phone tier, compare imatrix Q4_K_M / IQ4_XS / Q5_K_M,
   add grammar-constrained decoding to the eval harness.
5. Build a fresh held-out suite; the 36 pilot cases have been inspected repeatedly.
