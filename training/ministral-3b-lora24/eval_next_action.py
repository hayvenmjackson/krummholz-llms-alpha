"""Held-out next-action check for the Ministral 3 3B comparison.

The Mistral template emits [TOOL_CALLS]name[ARGS]{json}; this parser reads that
format, compares tool name and arguments with the gold final assistant call.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "minicpm5-1b-lora24"))
import data_contract as dc  # noqa: E402

CALL_RE = re.compile(r"\[TOOL_CALLS\]\s*([A-Za-z0-9_]+)\s*\[ARGS\]\s*(\{.*?\})(?=\[TOOL_CALLS\]|$)", re.S)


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


def parse_calls(text: str) -> list[dict]:
    calls = []
    for name, raw in CALL_RE.findall(text.replace("\r", "")):
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            args = {}
        calls.append({"name": name, "arguments": args if isinstance(args, dict) else {}})
    return calls


def values_equal(gold, got) -> bool:
    if isinstance(gold, bool) or isinstance(got, bool):
        return gold == got
    if isinstance(gold, (int, float)) and isinstance(got, (int, float)):
        return float(gold) == float(got)
    if isinstance(gold, dict) and isinstance(got, dict):
        return set(gold) == set(got) and all(values_equal(gold[k], got[k]) for k in gold)
    if isinstance(gold, list) and isinstance(got, list):
        return len(gold) == len(got) and all(values_equal(a, b) for a, b in zip(gold, got))
    return str(gold).strip() == str(got).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--data-dir", default="/workspace/data/mix")
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = dc.read_jsonl(Path(args.data_dir) / "val.jsonl")[0]
    rows = [row for row in rows if row.get("meta", {}).get("kind") == "next_action"]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[: args.n]
    tokenizer, model = load(args.model, args.adapter)
    results = []
    for row in rows:
        messages = row["messages"]
        last = messages[-1]
        gold = last.get("tool_calls") or []
        prefix = messages[:-1]
        text = tokenizer.apply_chat_template(prefix, tools=row.get("tools") or None,
                                             tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id,
                                 eos_token_id=tokenizer.eos_token_id, use_cache=True)
        generated = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        generated = generated.replace("<s>", "").replace("</s>", "").strip()
        parsed = parse_calls(generated)
        gold_name = ((gold[0].get("function") or {}).get("name") if gold else None)
        gold_args = ((gold[0].get("function") or {}).get("arguments") if gold else {})
        if isinstance(gold_args, str):
            try:
                gold_args = json.loads(gold_args)
            except json.JSONDecodeError:
                gold_args = {}
        got_name = parsed[0]["name"] if parsed else None
        got_args = parsed[0]["arguments"] if parsed else {}
        results.append({"id": row["id"], "gold_name": gold_name, "gold_args": gold_args,
                        "generated": generated[:1200], "parsed_name": got_name, "parsed_args": got_args,
                        "parse_ok": bool(parsed), "name_ok": got_name == gold_name,
                        "args_ok": bool(parsed) and values_equal(gold_args, got_args),
                        "exact": bool(parsed) and got_name == gold_name and values_equal(gold_args, got_args)})
    n = max(1, len(results))
    summary = {"n": len(results), "parse": sum(r["parse_ok"] for r in results),
               "name": sum(r["name_ok"] for r in results), "args": sum(r["args_ok"] for r in results),
               "exact": sum(r["exact"] for r in results)}
    payload = {"model": args.model, "adapter": args.adapter, "summary": summary, "results": results}
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
