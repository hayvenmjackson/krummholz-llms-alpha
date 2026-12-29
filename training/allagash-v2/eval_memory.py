"""Small memory-tool behavior check on the six held-out memory scenarios.

Runs the prompt up to the first assistant action and compares the first memory
tool name (or verifies that no tool is called for no-tool/offline rows).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "minicpm5-1b-lora24"))
import data_contract as dc  # noqa: E402

MISTRAL_CALL = re.compile(r"\[TOOL_CALLS\]\s*([A-Za-z0-9_]+)\s*\[ARGS\]\s*(\{.*?\})(?=\[TOOL_CALLS\]|$)", re.S)


def load(backend: str, model_dir: str, adapter: str | None):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False,
                                              fix_mistral_regex=backend == "ministral")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if backend == "ministral":
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=False,
            attn_implementation="sdpa")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=False,
            attn_implementation="sdpa")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model


def generate(backend, tokenizer, model, messages, tools, max_new_tokens: int):
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if backend == "minicpm":
        kwargs["enable_thinking"] = False
    text = tokenizer.apply_chat_template(messages, tools=tools or None, **kwargs)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    eos = [tokenizer.eos_token_id]
    if backend == "minicpm":
        eos.append(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id, eos_token_id=eos, use_cache=True)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)


def first_call(backend: str, text: str):
    if backend == "ministral":
        match = MISTRAL_CALL.search(text.replace("\r", ""))
        return match.group(1) if match else None
    calls, _ = dc.parse_tool_calls(text)
    return calls[0]["name"] if calls else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["minicpm", "ministral"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--data", default=str(Path(__file__).resolve().parent / "data" / "memory.val.jsonl"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    tokenizer, model = load(args.backend, args.model, args.adapter)
    results = []
    for row in rows:
        messages = row["messages"]
        expected = row["meta"]["actions"][0]
        first_assistant = next(i for i, message in enumerate(messages) if message["role"] == "assistant")
        prefix = messages[:first_assistant]
        generated = generate(args.backend, tokenizer, model, prefix, row.get("tools"), args.max_new_tokens)
        if args.backend == "ministral":
            generated_clean = generated.replace("<s>", "").replace("</s>", "").strip()
            name = first_call(args.backend, generated_clean)
            generated = generated_clean
        else:
            name = first_call(args.backend, generated)
        expected_name = None if expected == "none" else expected
        results.append({"id": row["id"], "expected": expected_name, "got": name,
                        "pass": name == expected_name, "generated": generated[:1000]})
    summary = {"n": len(results), "passed": sum(1 for r in results if r["pass"])}
    payload = {"backend": args.backend, "model": args.model, "adapter": args.adapter,
               "summary": summary, "results": results}
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)
    for item in results:
        if not item["pass"]:
            print("FAIL", item["id"], "expected", item["expected"], "got", item["got"], "|", item["generated"][:300])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
