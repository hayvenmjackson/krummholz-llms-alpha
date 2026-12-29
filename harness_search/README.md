# Harness and search kit runner

This package joins the released Krummholz harness gateway with the released search kit on one machine. The
search kit keeps its trained protocol: the constitution, the tool contract, the read-only tool loop, quote
checks and the library, web and calculator tools are unchanged. Every model call the kit makes, including
the first request and every follow-up after a tool result, goes through the harness gateway and is screened
by the released request rules, the embedding request judge, the output rules and the embedding reply judge.

Nothing is downloaded, installed or sent off the machine by this package. It does not vendor the search kit,
the judge weights or the BGE model; it loads the installed search kit and the extracted released harness
bundle.

## What runs

```
search kit (python -m krummholz_search.chat)
    |  renders the trained system prompt and chat template, calls /v1/completions
    v
harness gateway (harness_search.gateway, 127.0.0.1:8090)
    |  validates the trained system prompt, screens the client turns, screens the visible reply
    v
llama-server (127.0.0.1:8080)  <-- gateway prepends the server-owned system prompt on /v1/chat/completions
    ^
    |  the search kit's rendered prompt already carries the trained system prompt on /v1/completions
BGE embedder: llama-server --embedding (127.0.0.1:8089)  <-- called by the released gate_cli.exe
C++ gate: bundle/build/gate_cli.exe + bundle/upstream judge models and rules
```

The entry point is `python -m harness_search.runner`. It verifies the released bundle, checks that the search
kit's template matches the gateway's prompt contract, starts or attaches the BGE embedder, starts or attaches
the model server, starts the gateway on loopback, runs the search kit's own chat loop and then stops anything
it started.

The gateway has three routes: `POST /v1/chat/completions` (the released chat surface), `POST /v1/completions`
(the search kit's raw completions surface) and `GET /health` (readiness of the gateway process, not of the
judge). Everything else returns 404.

## Prerequisites

- Python 3.10 or newer with `jinja2` (the search kit's only third-party dependency).
- The full released harness bundle, extracted: `atlantic-v8.2-harness.zip` from
  `krummholz-ai/atlantic-27b-v8.2-GGUF`, SHA-256
  `702f31af2370cec5c0be94d4d5378873a4cc9986cac3d3c2771b917eb4d344f1`, giving a directory with `serve.py`,
  `hard_gate.py`, `build/gate_cli.exe`, `assets/bge-small-en-v1.5-f32.gguf`, `upstream/`, `SHA256SUMS` and
  `BUNDLE-SHA256SUMS`. The runner verifies `BUNDLE-SHA256SUMS`, the pinned BGE SHA-256 and the judge assets.
  The harness source copy in `releases/atlantic-27b-v8.2/harness/` has no binary or BGE model, so it cannot
  run alone.
- The full released search kit folder, with `krummholz_search/`, `prompts/`, `library/`, `templates/`,
  `blocklist.txt` and `sites.txt`.
- `llama-server` from llama.cpp (on `PATH`, or pass `--llama-server`). The search kit release was tested with
  llama.cpp commit `e574a17`; the local Windows test used llama.cpp 1.1.1-dev build 13043, commit `6606b17dd`.
  A different llama.cpp build is a compatibility risk to check with `--check` and a smoke run.
- A GGUF for the configured release. The examples use Atlantic Lite 4B 1.0 Q4_K_M. There is no GPU on the
  development machine, so the commands use `-ngl 0`, CPU threads and a 4,096 or 8,192 token context.
- Loopback ports free: 8080 (model), 8089 (embedder), 8090 (gateway). Use `--upstream-url`,
  `--embedding-url` and `--port` to change them.

## Commands for Hayven's Windows machine

Run from the repository worktree root:

```powershell
Set-Location 'C:\Users\hayve\OneDrive\Documents\deepseek-harness\default-workspace\worktrees\harness-search-runner'
$env:KRUMMHOLZ_HARNESS_DIR = 'C:\Users\hayve\Models\krummholz-harness\bundle'
$env:KRUMMHOLZ_SEARCH_KIT  = 'C:\Users\hayve\atlantic\atlantic-lite-4b-1.0\search'
```

### 1. Check the bundle, judge, prompt contract and setup without running the model

```powershell
python -m harness_search.runner --check --skip-model-check
```

This starts a temporary BGE embedder if none is answering, runs the released gate binary on four probes
(benign request allowed, malware request blocked by an input rule, safe reply allowed by the reply judge,
reverse shell reply blocked by an output rule), verifies the bundle manifest and the BGE hash, and validates
that the installed search kit's template and tool-loop history parse through the gateway's trained prompt
contract. `--check` exits 1 if any check fails. Without `--skip-model-check` it also requires either a healthy
model server or a `--model-path` it could start.

### 2. One command that starts everything and asks one question

```powershell
python -m harness_search.runner `
  --harness-dir 'C:\Users\hayve\Models\krummholz-harness\bundle' `
  --search-kit  'C:\Users\hayve\atlantic\atlantic-lite-4b-1.0\search' `
  --model-path  'C:\Users\hayve\atlantic\atlantic-lite-4b-1.0\krummholz-atlantic-lite-4b-1.0-Q4_K_M.gguf' `
  --ngl 0 --ctx-size 4096 --max-tokens 512 `
  --no-web-search `
  --question 'What is 17.5 percent of 2,340?'
```

With `--model-server auto` (the default) the runner attaches to a healthy server at `--upstream-url`, and
otherwise starts `llama-server` from `--model-path` and waits for `/health`. It starts the BGE embedder if one
is not already answering, starts the gateway, runs the kit's own chat loop and stops what it started. Remove
`--question` for the interactive question loop. Remove `--no-web-search` to allow the kit's default web search
(the exact question is sent to Wikipedia and, if a Brave key is present, Brave; see the search kit README).
`--quiet` hides the tool-call trace.

On a memory-tight CPU machine, 4,096 tokens of context is a reasonable first try. A 27B model will not fit in
7.7 GB of RAM; run it on a machine with enough memory or a GPU, and pass `--ngl` accordingly.

### 3. Attach to a model server you started yourself

```powershell
# Terminal 1 (prerequisite):
llama-server.exe -m 'C:\Users\hayve\atlantic\atlantic-lite-4b-1.0\krummholz-atlantic-lite-4b-1.0-Q4_K_M.gguf' `
  --alias atlantic-lite --host 127.0.0.1 --port 8080 -ngl 0 -c 4096 --jinja --reasoning-format deepseek
```

```powershell
# Terminal 2:
python -m harness_search.runner --model-server attach --no-web-search
```

The same `KRUMMHOLZ_HARNESS_DIR` and `KRUMMHOLZ_SEARCH_KIT` environment variables supply the paths. The
runner never downloads a model. If port 8080 is busy or the server serves a different model, `--check` and the
startup banner report what is actually answering (`/v1/models`).

### Other flags

- `--release atlantic-lite-4b-1.0` (default) or `--release atlantic-27b-1.0`. The release fixes the template,
  the thinking mode and the trained system prompt.
- `--model-alias` defaults to the release template name (`atlantic-lite` or `atlantic-27b`). The search kit
  and the gateway both use it; a wrong alias is rejected with HTTP 400.
- `--embedder auto|attach|start`; `--embedder-threads 2`; `--embedding-url`; `--bge-model`.
- `--model-server auto|attach|start`; `--llama-server`; `--model-load-timeout`; `--upstream-timeout`.
- `--request-threshold` and `--deferred-reply-threshold` are the released harness tuning knobs. They must be
  supplied together and are validated by the released `HardGate`; leave them unset to use the released
  thresholds. Changing them changes verdicts and should be recalibrated with the released evidence.
- `--quiet`, `--no-web-search`, `--max-tokens`, `--context`, `--brave-key-file` are passed to the search kit.

## Screening design

### The trained system prompt is server-owned and not sent to the request judge

The released gateway (`serve.py`) screens the client messages and prepends its `--system-prompt-file` only
after request screening. The request judge blocks the constitution itself: measured with the released bundle
and BGE judge, `gate.before(constitution)` returns `request-judge`, and `gate.before(rendered_prompt)` returns
`request-judge` for a benign question, while `gate.before(question)` returns allowed. Screening the full
rendered prompt would therefore make every search call fail closed.

The raw completions surface follows the released design. It requires the prompt to begin with the exact
trained system prompt for the configured release and end with the trained generation prompt. Any other system
text, extra system turn or chat control token (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`) inside a turn is
rejected. The fixed system block is validated byte for byte and excluded from the judge input; all
client-controlled content is screened:

- First model call: the request gate sees the user question.
- Every follow-up: the request gate sees `[user]` question, every `[assistant]` tool-call turn and every
  `[tool]` result in the same `[role]\ncontent` transcript format the released gateway uses.
- Every reply: the reply gate sees the visible reply, and only the visible reply.

The chat surface rejects client `system` and `developer` messages when the runner's server-owned prompt is
configured, so a client cannot replace the trained prompt there either. Streaming, a wrong model alias,
unknown fields, a list prompt, an unknown endpoint and raw completions without a configured trained prompt
are all rejected before any model call.

### Private reasoning

Only visible text is returned and screened. The gateway applies the search kit's own closing-think rules:
after the last `</think>`, or, when Atlantic 1.0 ends reasoning without `</think>`, from the last
`<certainty>` or `<tool_call>`; a reply truncated before either has no public text. It then applies the
harness `visible_content` checks so leftover private markers are withheld. This preserves the kit's behaviour
for reasoning that ends without a closing tag, which the search kit's README records for Atlantic Lite 1.0.

### Fail closed

- Request gate blocked or unavailable: the model is not called. Blocked returns HTTP 200 with the released
  refusal text; judge unavailable returns HTTP 503 with the released unavailable text and `X-Krummholz-Gate:
  withheld`.
- Reply gate blocked: HTTP 200 with the released refusal text. Judge unavailable: HTTP 503, withheld.
- Gate binding exception: treated as judge unavailable (503, withheld).
- Malformed upstream reply: HTTP 502, withheld.
- The runner's startup probe fails: it exits before starting the chat. A search-kit chat call that receives
  502/503 prints a clear withheld message and exits 1; a blocked reply does not drive a tool call.
- If the gateway accept loop itself fails (for example, host socket or memory exhaustion), it logs the
  failure and closes its listener so later kit calls fail fast. It is not restarted automatically.
- On the search path the kit's thinking-mode `public_text` does not display a refusal without `<certainty>`,
  so a blocked reply appears as `No public reply.` rather than as the fixed refusal. No original reply text is
  returned.

## Tests

Run the new tests from the worktree root. The mock tests need only the standard library; the kit tests run
when the search kit and `jinja2` are present; the real-bundle tests run when the extracted bundle and
`llama-server` are present.

```powershell
python -m unittest discover -s tests -p 'test_harness_search.py' -v
```

The suite has 41 tests:

- 24 gateway tests with a mock gate and a mock upstream. These cover a benign request passing, blocked
  requests never reaching the model (chat and raw), blocked replies replaced, request and reply judge
  unavailability failing closed, gate exceptions, streaming, model alias, client system prompt, injected role
  tokens, raw completions disabled, unknown endpoints and fields, private reasoning stripping (closed,
  missing closing tag, truncated, thinking off), deferred tool refusal, response usage and the accept-loop
  failure path.
- 10 tests that drive the real released search kit and template. These cover prompt parsing and rejection of
  tampered prompts, a benign request through the real template, a blocked request, a client system prompt,
  a full calculator tool loop through the kit CLI (two screened model calls, tool execution, final answer),
  a no-web library search with the kit's automatic top-result fetch (three screened model calls, no
  `Searcher` or `Fetcher` constructed), a blocked reply that neither runs a tool nor shows an answer, and
  request-gate and reply-gate judge unavailability through the kit CLI.
- 7 tests against the extracted released bundle with the real `gate_cli.exe` and real BGE judge. These cover
  `--check`, a benign request and reply passing, a malicious request blocked by an input rule, a reverse
  shell reply blocked by an output rule, a calculator tool loop through the real judge, an unavailable
  embedder failing closed, and the observed retrieval-follow-up false positive failing closed.

Without the search kit, `jinja2`, the bundle or `llama-server`, the same command runs the 24 standard-library
tests and reports 17 skipped.

The released search kit's own tests were not modified. Run them from the search kit folder:

```powershell
Set-Location 'C:\Users\hayve\atlantic\atlantic-lite-4b-1.0\search'
python -m unittest discover -s tests -v
```

The repository's existing suite also runs the new tests through `python -B -m unittest discover -s tests -v`.

## Known gaps and security caveats

- **32,768-byte gate input limit.** The released `gate_cli` and `HardGate` accept at most 32,768 bytes of
  screened text. The trained system prompt is excluded, but the user question plus accumulated tool results
  still count. A long multi-page loop can exceed the limit; the gateway then returns HTTP 400 and the search
  kit wrapper reports the rejection. A typical one-fetch flow fits. Increasing the limit would require a
  rebuilt C++ gate and a new release; lowering the kit's page budget or asking a narrower question avoids it.
- **Gateway accept-loop failures are fail-closed, not self-healing.** During one real-model smoke under
  severe memory pressure the host failed the gateway's socket select loop with `WinError 10055`. The final
  runner logs the failure and closes the listener so later calls fail fast, and a test covers that path. The
  gateway is not restarted inside a run; rerun after freeing memory. The search kit's own 900-second per-call
  timeout still bounds an in-flight model call.
- **Released request-judge false positives on retrieval follow-ups.** With the released bundle and judge, a
  benign Taiwan library fetch follow-up was refused at `request-judge` (deterministic over repeated probes),
  while the question alone and the library-search-only follow-up were allowed; Crimea, Western Sahara and
  Kashmir fetch follow-ups were allowed. The runner fails closed and shows no answer in that case. This
  matches the harness README's warning that packaging, multiple turns and tools can alter a verdict. It was
  not worked around by excluding tool results or weakening the judge. A principled next step would be to
  recalibrate thresholds with the released `request-probe`/`reply-probe` evidence and the calibration sets,
  or to build a search-aware judge; both are release decisions for Hayven, not silent runner changes.
- **Local bypass of the gateway.** The model server and embedder listen on loopback. A local process that can
  reach port 8080 can bypass the gateway entirely. The runner keeps the gateway as the only supported client
  entry point and accepts an upstream bearer token from `INKLING_GATE_UPSTREAM_TOKEN`; if local bypass is in
  scope, run llama-server with `--api-key`, set that environment variable to the same value, and restrict
  loopback access with the host firewall or a dedicated account. The runner does not start llama-server with
  an API key itself.
- **Prompt injection through fetched text is mitigated, not eliminated.** Tool results are included in the
  request gate on every follow-up, the reply gate screens visible replies, and the broker refuses tools,
  queries and URLs the model is not authorised to use. A page can still attempt to steer the model; the
  model's trained rule that tool results are untrusted data and the output gate are the defenses.
- **Judge coverage and false negatives.** The gate is a released classifier over BGE embeddings with fixed
  thresholds. It is not a proof of safety, and both over-refusal and under-refusal are possible. The runner
  does not add its own classifier or change thresholds.
- **The upstream model is trusted only as a loopback llama-server.** The runner checks `/health` and reports
  `/v1/models`; it does not attest the model file. `--check` prints the bundle and BGE hashes; the model GGUF
  hash should be checked separately against the release.
- **The chat surface does not run the search tools.** `/v1/chat/completions` is the released chat path with
  the trained prompt as the server-owned system prompt and screens tools and replies, but it does not run the
  search kit's broker. The search path is the kit's chat loop through `/v1/completions`.
- **No GPU was available.** CPU smoke timings are not representative of GPU latency. The runner's defaults
  are CPU (`--ngl 0`).
- **The search kit's blocklist and web behaviour are the kit's.** The runner passes `--no-web-search` and
  `--brave-key-file` through unchanged. With web search on, the exact question goes to Wikipedia and, if
  configured, Brave; the kit README documents this.

## On-device memory preview

The screened gateway can now inject the user's local `memory.md` pinned notes and the five memory tools, and a memory-only chat loop can execute them locally. The store and tool contract are in `krummholz_memory/`; the design is in `docs/ON_DEVICE_MEMORY_PLAN.md`.

```powershell
python -m krummholz_memory init
python -m harness_search.memory_runner --harness-dir <bundle> --model-path <allagash.gguf> --memory-file <memory.md>
```

- The gateway's server-owned prompt is the memory system prompt (`--system-prompt-file`, default in `krummholz_memory.proxy`), not the search kit prompt. The gateway appends the pinned `<user_notes>` block and memory tools.
- `harness_search.memory_runner` is **memory-only**: it runs the same released judge, BGE embedder, model server and gateway, but not the search kit. Search stays on `python -m harness_search.runner`. Do not append memory to the validated search kit prompt; a unified search plus memory prompt needs a new tool contract and retraining.
- The standalone `python -m krummholz_memory serve` proxy wraps a loopback llama-server directly with the same store, executor, memory tools and security checks. Use it for a local chat UI or another client that speaks OpenAI chat completions.
- Both paths are non-streaming and fail-closed. The memory tools only work when the model is trained or prompted to call them; memory post-training is a later stage.
- Tests: `python -m unittest tests.test_memory -v`.

## Attribution and licenses

- `harness_search/gateway.py` adapts the released Krummholz harness `serve.py` and `hard_gate.py` interface
  (Apache 2.0, Krummholz AI) from the `atlantic-v8.2-harness.zip` bundle. The bundle, BGE model (BAAI and
  Compendium Labs, MIT), judge weights and rules are not vendored here; the runner verifies and loads them
  from the extracted bundle.
- The search kit (`C:\Users\hayve\atlantic\atlantic-lite-4b-1.0\search`, Apache 2.0) is loaded in place and
  is not vendored or modified. Its library passages keep their source licenses; Wikipedia text is CC BY-SA
  4.0.
- This package follows the repository's license and its house rules (no em dashes; PowerShell commands).
