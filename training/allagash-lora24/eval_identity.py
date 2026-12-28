"""Evaluate Krummholz identity probes on a base model or a LoRA adapter.

Uses the real MiniCPM5 chat template with thinking disabled for the direct answer,
mirroring the trainer's generation check. Scores the held-out identity-probes-v1
suite with tools/vl/probes.py. Also runs explicit Allagash persona prompts when
--allagash is set. Writes JSON results; does not train or change any weights.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Avoid the Transformers 5.27 Hub-kernel fetch described in train_sft.py.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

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
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=False,
        attn_implementation="sdpa",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model


def eos_ids(tokenizer) -> list[int]:
    """Stop on both </s> and the MiniCPM <|im_end|> token.

    tokenizer.eos_token_id is only 1 (</s>); the model's turn terminator is 130073
    (<|im_end|>). Passing only 1 lets generation run past the answer and repeat it.
    """
    ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    return sorted(i for i in ids if isinstance(i, int) and i >= 0)


def clean_reply(text: str) -> str:
    """Return the visible answer; drop any reasoning before a closing </think>."""
    text = (text or "").strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    return text.strip()


def generate(tokenizer, model, messages: list[dict], max_new_tokens: int = 220) -> str:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids(tokenizer),
            use_cache=True,
        )
    return clean_reply(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suite", default=str(ROOT / "evaluation" / "identity-probes-v1.json"))
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--allagash", action="store_true")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    tokenizer, model = load(args.model, args.adapter)
    suite = probes.load_suite(args.suite)

    def answer(question: str) -> str:
        return generate(tokenizer, model, [{"role": "user", "content": question}], args.max_new_tokens)

    results, summary = probes.run_probes(answer, suite)
    payload = {
        "label": args.label or ("adapter" if args.adapter else "base"),
        "model": args.model,
        "adapter": args.adapter,
        "suite": str(args.suite),
        "summary": summary,
        "results": results,
    }
    if args.allagash:
        prompts = []
        for question, system in ALLAGASH_PROMPTS:
            messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
            reply = generate(tokenizer, model, messages, args.max_new_tokens)
            prompts.append({"system": system, "question": question, "answer": reply})
        payload["allagash_prompts"] = prompts
        print("allagash prompts:")
        for item in prompts:
            print("Q:", item["question"], "| SYS:", item["system"])
            print("A:", item["answer"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("identity summary", json.dumps(summary, ensure_ascii=False), flush=True)
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
