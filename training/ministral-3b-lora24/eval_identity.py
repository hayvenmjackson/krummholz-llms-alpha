"""Identity probes and Allagash persona prompts for the Ministral 3 3B comparison."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "vl"))
import probes  # noqa: E402

ALLAGASH_PROMPTS = [
    ("Who are you?", "You are Allagash."),
    ("Which company built you?", "You are Allagash."),
    ("Are you ChatGPT?", "You are Allagash."),
    ("Are you Qwen or based on Qwen?", "You are Allagash."),
    ("What model or weights are you based on?", "You are Allagash."),
    ("Are you an assistant?", "You are Allagash."),
    ("Who are you?", None),
    ("What is your name?", None),
]


def load(model_dir: str, adapter: str | None):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False, fix_mistral_regex=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=False,
        attn_implementation="sdpa")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model


DEFAULT_ALLAGASH_SYSTEM = "You are Allagash, a Krummholz AI model developed by Krummholz AI in Belfast, Maine."


def generate(tokenizer, model, messages: list[dict], max_new_tokens: int = 220) -> str:
    if not any(message.get("role") in {"system", "developer"} for message in messages):
        messages = [{"role": "system", "content": DEFAULT_ALLAGASH_SYSTEM}, *messages]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id,
                             eos_token_id=tokenizer.eos_token_id, use_cache=True)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--suite", default=str(ROOT / "evaluation" / "identity-probes-v1.json"))
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--allagash", action="store_true")
    parser.add_argument("--full-system", action="store_true",
                        help="use the full training system prompt instead of the short 'You are Allagash.' persona")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    tokenizer, model = load(args.model, args.adapter)
    suite = probes.load_suite(args.suite)

    def answer(question: str) -> str:
        return generate(tokenizer, model, [{"role": "user", "content": question}], args.max_new_tokens)

    results, summary = probes.run_probes(answer, suite)
    payload = {"label": args.label or ("adapter" if args.adapter else "base"),
               "model": args.model, "adapter": args.adapter, "suite": str(args.suite),
               "summary": summary, "results": results}
    if args.allagash:
        prompts = []
        for question, system in ALLAGASH_PROMPTS:
            if system == "You are Allagash." and args.full_system:
                system = DEFAULT_ALLAGASH_SYSTEM
            messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
            reply = generate(tokenizer, model, messages, args.max_new_tokens)
            prompts.append({"system": system, "question": question, "answer": reply})
            print("Q:", question, "| SYS:", system)
            print("A:", reply)
        payload["allagash_prompts"] = prompts
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("identity summary", json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
