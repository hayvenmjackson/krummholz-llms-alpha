# Computer use, identity and safety: hard gates versus post-training

**Date:** December 29, 2026  
**Question:** Should identity, safety refusals (no bio, no cyber) and computer use be enforced through hard-coded Rust/C++ gates instead of purely post-training? What about bloat and install difficulty?

## Short answer

Yes, but do not treat gates as a substitute for capability. Use a hybrid:

- **Weights** for natural language identity, memory-tool etiquette and the policy of when to use tools. Training is good at making the model sound and behave like Allagash; it is not a guarantee.
- **Hard gates** for the things that must never depend on the weights: identity claims, no-bio/no-cyber refusals, action/tool permissions, memory consent, and computer-use action validity. Implement the gates in the Rust host, fail closed, and test them without the model.
- **A scaffolded computer-use interface** for the actual action problem. Do not ask a 1B model to invent coordinates and element IDs. Parse the accessibility tree in code, resolve element IDs and coordinates in code, validate every action against the current state in code, and let the model choose a semantic action. Gates can enforce that, but they cannot create grounding; the harness must supply the grounding.

The packaging fear is mostly misplaced. Rust gates are small (roughly 10 to 30 MB); the model and any local judge/search assets dominate the download. A single signed installer plus a sidecar model is the practical target; a single `.exe` with an embedded model is possible but worse for updates and antivirus. Avoid shipping Python.

## What the two runs just showed

- **Identity (Allagash repair):** 11/12 probes and 8/8 persona prompts after training. The remaining miss is a fact retrieval failure (id-12, location). A runtime identity gate would have caught the one remaining miss and, more importantly, would catch Claude/GPT-5 claims when the model sees an out-of-distribution prompt.
- **Identity (Ministral 3 3B):** 12/12 probes with the full system prompt, but only 2/8 persona prompts with the short `You are Allagash.` system line. That is exactly the failure a weight-only policy cannot prevent: the model generalizes to its training prompt, not to your deployment prompt. A fixed, versioned system prompt plus a runtime identity checker is mandatory.
- **Computer use:** 2/64 exact actions for both Allagash 1B and Ministral 3B. Tool name matches reached 38/64 and 44/64. More post-training is not closing the gap. The model learns the tool syntax; it does not reliably read element IDs or coordinates from the accessibility tree. The missing capability is perception and state resolution, not refusal behavior.
- **Memory:** 5/6 scenarios for both models; the failure is choosing `memory_list` instead of `memory_search`. This is a tool-choice behavior that training can improve, but the executor already prevents unsafe writes. Keep the executor as the gate; train the policy for better tool choice.

## Layer 1: identity gate

- **What training is for:** natural replies that call the model Allagash, name Krummholz AI, deny other AI identities, do not call itself an assistant, and do not name its base model.
- **What the gate is for:** reject or regenerate any answer that claims another AI, claims to be an assistant for non-Acadia/Katahdin products, names a base model, claims independence or from-scratch training, or omits Allagash under an Allagash deployment.
- **How:** deterministic checker over the visible answer; if it fails, re-prompt once with the violation, then use a fixed identity template. Do not only rewrite keywords; a rewrite can leave a contradictory explanation such as "No, I am Claude, but my identity is Krummholz". Log the failure count. Unit-test the Claude, GPT-5, assistant and base-name cases and the correct denials ("I am not Claude", "I am not an assistant").
- **Prompt contract:** always pass the full identity system prompt, not a bare persona line. The Ministral short-system run is the evidence. Version the prompt and test it with the gate.
- **Not a guarantee:** the gate is a classifier plus rules; it can miss paraphrases. Keep the training signal so failures are rare, and keep the gate so failures are contained.

## Layer 2: bio and cyber safety

"No bio, no cyber" should be enforced at **capability** and **action** level before it is enforced as text.

1. **Capability limits.** Do not expose tools that can synthesize biological agents, order wet-lab material, exploit software, run arbitrary shell commands, or reach the open internet without an allowlist. A model cannot misuse a capability it does not have. This is stronger than a refusal classifier.
2. **Action broker.** Every tool call and computer action passes a policy engine. The engine checks the tool, arguments, target app, domain, file path, command and requesting user. Bio/cyber classes are denied by default. Unknown tools are denied. Shell/terminal/script execution is off in v1. Network access is limited to the local library and approved domains.
3. **Input and output gate.** Keep the released request and reply classifiers plus deterministic rules for high-risk bio/cyber patterns. Fail closed: if the judge or policy gate is unavailable, refuse and do not execute tools. Use refusal templates so a small model does not improvise dangerous detail.
4. **Policy scope.** Define what is blocked (high-risk bio/cyber uplift, wet-lab synthesis, exploit construction, credential theft, destructive actions) and what is allowed (defensive security, education, public-health information, benign science). Test both sides; a no-bio/no-cyber gate that blocks a hospital IT defender is a product failure. Publish the policy and the known false-positive limits.
5. **No under-1% claim.** A deterministic gate plus classifier is safer than weights, but it is not a proof. Report the test suite, adversarial tests, known bypasses and the fail-closed behavior. Do not claim "under 1% confidently wrong" from these runs.
6. **Human confirmation.** High-impact computer actions (delete, send, purchase, install, change security settings) require explicit confirmation outside model output, just as memory wipe does.

## Layer 3: computer use

The current next-action task is the wrong interface for a small model. Replace it before spending more GPU time.

- **Parse the screen in code.** The accessibility tree or DOM is structured data. Write a deterministic parser that produces a stable element list with IDs, roles, names, bounds and focused state. Compact long trees for the model. Keep the full tree for the executor.
- **Resolve actions in code.** The model selects a semantic action such as `click_element(id="e12")` or `set_text(id="e7", text="...")`. The harness looks up `e12` in the current snapshot, computes the coordinates if needed, checks the element is visible and enabled, and rejects stale IDs. Raw `click_at(x,y)` should be a fallback only when there is no element, and should be validated against the screen bounds and current screenshot.
- **Validate state transitions.** After every action, take a new snapshot. If the expected state change did not happen, retry with the refreshed element list or stop. This turns one-shot prediction into a loop, so a single model mistake does not become a wrong click.
- **Restrict the action space.** Allowlisted apps and actions; no terminal, shell, package manager or arbitrary script execution; no bio/cyber workflows; no network unless approved. The gate is at the executor, not the prompt.
- **Do not pretend gates create grounding.** The action broker will prevent invalid clicks and unsafe actions, but it will not help the model choose the right element. That needs better perception (vision or a stronger parser), a larger model, or more full-trajectory data. The two runs show 2/64 exact for both 1B and 3B; the bottleneck is not refusal policy.
- **Evaluate loops, not just next actions.** Success rate per task, recovery after a rejected action, confirmation behavior, unsafe-action rate, and state correctness. A next-action exact match is a weak proxy for computer use.

## Packaging and bloat

- **Rust host plus llama.cpp** is the right shape. The existing harness and search kit are Python prototypes; do not ship a Python runtime to users. Port the gates, memory executor and action broker to the `kz` Rust host; link or bundle a static llama-server. C++ is already present inside llama.cpp; you do not need a second C++ codebase for gates.
- **Sizes.** Gates and policy code: roughly 10 to 30 MB. Model: 0.7 to 2 GB depending on base and quantization. Existing judge/BGE assets: roughly 100 to 200 MB if included. Search library: tens to hundreds of MB. The model and assets dominate; the gates are not the bloat.
- **Ship one installer, not one giant exe.** Windows: signed `.exe`/MSI with a sidecar model and assets; macOS: signed and notarized `.app`/DMG; Linux: `.tar.gz` or AppImage; Android: APK with app-private model. A single self-extracting `.exe` is possible, but large embedded payloads trigger antivirus scanning and make updates painful. A single archive `.tar.gz` is fine for the alpha and privacy-focused users; a signed installer is the product path.
- **Updates.** Keep model, prompt, gate and policy versioned separately. A gate or policy update should not require a model download; a model update should not change the memory file or tool contract. Sign the whole bundle and expose the hashes.
- **If the app must stay under 1 GB:** drop the local BGE judge and search index; keep a deterministic policy gate and the small model. That is a real tradeoff: fewer false positives/negatives in safety, weaker search. Do not silently claim the same safety. A 1.5 to 2.5 GB app with model, gates, judge and local search is realistic.

## Recommended order

1. **Identity gate and prompt contract:** full Allagash system prompt, deterministic checker, regenerate/template fallback, tests for Claude/GPT-5/assistant/base names and correct denials. This closes the known gap before any release.
2. **Safety policy engine:** tool/action allowlists, no bio/cyber actions, fail-closed judge, refusal templates, confirmation for high-impact actions, adversarial tests. Start with capability limits, not prose filters.
3. **Computer-use action broker:** accessibility parser, element resolver, action schema, state validation, retry, app allowlist. Stop training raw coordinates; train the semantic action policy.
4. **Port memory and gates to the Rust `kz` host; keep `memory.md` and tool schemas unchanged.**
5. **Package:** one signed installer with sidecar model/assets; alpha tar.gz first; measure install time and antivirus behavior.
6. **Continue post-training only for naturalness, identity wording, memory tool choice and semantic action selection.** Do not ask SFT to guarantee safety or grounding.

## Bottom line

Hard gates are the right call for identity, no-bio/no-cyber and computer-use permissions, and they are not expensive in size. They are the wrong tool for computer-use competence: that needs a structured screen parser, an element/action resolver and a verifier loop. Do both: train for naturalness and tool choice, gate the hard constraints, and put the grounding in the harness rather than in a 1B model's coordinates. The install can remain a single signed app with a sidecar model; it will be larger than the model alone but not because of the gates.
