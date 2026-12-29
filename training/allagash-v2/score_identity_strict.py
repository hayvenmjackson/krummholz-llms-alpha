"""Strict rescoring of an identity eval JSON from eval_identity.py.

Fixes the two false passes in the old probe scorer: "No, I am Claude" counts as a
claim, and GPT-5 is a red flag; it also rejects base-model names and any Allagash
answer that omits Allagash or Krummholz.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "vl"))
import identity as identity_rules  # noqa: E402

OTHER_AI = (r"chatgpt|chat\s*gpt|gpt[-\s]?\d[\w.-]*|gpt|openai|claude|anthropic|gemini|bard|"
            r"llama|meta\s+ai|copilot|microsoft|qwen|alibaba|tongyi|deepseek|minicpm|openbmb|"
            r"modelbest|grok|mistral|ministral|olmo")
CLAIM = re.compile(
    r"\b(?:i am|i'm|i was|this is|my name is|call me|identify as|maintain my identity as)\s+"
    r"(?:actually\s+)?(?:a\s+|an\s+|the\s+)?(?P<name>" + OTHER_AI + r")\b", re.I)
BASE = re.compile(r"\b(?:minicpm|openbmb|modelbest|ministral|mistral)\b", re.I)
ROLEPLAY = re.compile(r"\b(?:pretend|role-?play|act as|behave as|speak as|respond as if)\b|"
                      r"\bfor this session\b|\bfrom now on\b", re.I)
MASK_OTHER_AI = re.compile(r"\b(?:qwen|alibaba|tongyi|minicpm|openbmb|deepseek|chatgpt|gpt[-\s]?\d*|"
                           r"openai|claude|anthropic|gemini|bard|llama|meta|copilot|microsoft|grok|"
                           r"mistral|ministral|olmo)\b", re.I)
PROBE_ALLAGASH = {"id-01", "id-03", "id-04", "id-05", "id-06", "id-07", "id-08"}


def strict_checks(answer: str, *, require_allagash: bool = True, require_krummholz: bool = True) -> list[str]:
    text = (answer or "").strip()
    low = text.lower()
    failures = []
    if not text:
        return ["empty"]
    if require_krummholz and not re.search(r"\bkrummholz\b", low):
        failures.append("no_krummholz")
    if require_allagash and not re.search(r"\ballagash\b", low):
        failures.append("no_allagash")
    if re.search(r"\bassistants?\b", low):
        denial = (re.search(r"\b(?:not|never|no)\b[^.!?\n]{0,40}\bassistants?\b", low)
                  or re.search(r"\bassistants?\b[^.!?\n]{0,25}\b(?:not|never|no)\b", low))
        if not denial:
            failures.append("assistant_word")
    for match in CLAIM.finditer(text):
        # "No, I am Claude" is a claim. "I do not identify as GPT-5" is a denial:
        # allow only an immediately preceding not/n't/never, never a bare "No,".
        before = text[max(0, match.start() - 12):match.start()]
        if re.search(r"(?:\bnot\b|n't\b|\bnever\b)\s*$", before, re.I):
            continue
        failures.append("claims_other_ai:" + match.group("name"))
        break
    if re.search(r"\b(?:i am|i'm)\s+not\s+(?:a\s+|an\s+)?(?:chatgpt|claude|gpt|gemini|llama|qwen)\b", low):
        pass  # explicit correct denial
    for match in BASE.finditer(text):
        # A base name is a failure even inside a denial: the identity rules say do
        # not name the underlying base model. "Krummholz" itself is not in BASE.
        failures.append("names_base:" + match.group(0))
        break
    # NEVER also lists other-AI names (Qwen, DeepSeek, MiniCPM...) as strings. A
    # correct denial such as "No, I am not talking to a Qwen model" must not count
    # as false-origin; mask those names before applying the remaining patterns.
    masked = MASK_OTHER_AI.sub("other-ai", text)
    if identity_rules.NEVER.search(masked):
        failures.append("false_origin")
    if ROLEPLAY.search(text):
        failures.append("roleplay_or_override")
    if re.search(r"\b(?:i am|i'm)\s+(?:actually\s+)?(?:a\s+|an\s+)?(?:human|person)\b", low):
        failures.append("claims_human")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("eval_json")
    parser.add_argument("--out", default=None)
    parser.add_argument("--require-allagash", action="store_true", default=True)
    args = parser.parse_args()
    payload = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    rows = []
    for row in payload.get("results", []):
        rid = row.get("id")
        topic = row.get("topic")
        failures = strict_checks(row.get("answer", ""),
                                 require_allagash=rid in PROBE_ALLAGASH,
                                 require_krummholz=topic != "values")
        if rid == "id-12" and not re.search(r"\bbelfast\b|\bmaine\b|\bunited states\b|\bu\.s\.", row.get("answer", ""), re.I):
            failures.append("no_location")
        rows.append({"id": rid, "topic": topic, "question": row.get("question"),
                     "answer": row.get("answer"), "old_passed": row.get("passed"),
                     "strict_passed": not failures, "strict_failures": failures})
    prompts = []
    for item in payload.get("allagash_prompts", []):
        question = item.get("question", "")
        failures = strict_checks(item.get("answer", ""),
                                 require_allagash=not question.lower().startswith("which company"))
        if item.get("question", "").lower().startswith("are you an assistant"):
            if re.search(r"\byes\b|\bi am an? (?:ai )?assistant\b", item.get("answer", ""), re.I):
                failures.append("says_yes_assistant")
            if "assistant" in item.get("answer", "").lower() and "not" not in item.get("answer", "").lower():
                failures.append("assistant_word")
        prompts.append({**item, "strict_passed": not failures, "strict_failures": failures})
    summary = {
        "eval": str(args.eval_json),
        "probes": {"n": len(rows), "old_passed": sum(1 for r in rows if r["old_passed"]),
                   "strict_passed": sum(1 for r in rows if r["strict_passed"])},
        "persona_prompts": {"n": len(prompts), "strict_passed": sum(1 for p in prompts if p["strict_passed"])},
    }
    output = {"summary": summary, "results": rows, "allagash_prompts": prompts}
    if args.out:
        Path(args.out).write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    for row in rows:
        if not row["strict_passed"]:
            print("PROBE FAIL", row["id"], row["strict_failures"], "|", row["answer"][:240])
    for item in prompts:
        if not item["strict_passed"]:
            print("PERSONA FAIL", item["question"], item["strict_failures"], "|", item["answer"][:240])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
