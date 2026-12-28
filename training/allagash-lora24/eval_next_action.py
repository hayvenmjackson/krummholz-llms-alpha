"""Evaluate next-action accuracy on held-out computer-use validation rows.

Uses the same prompt renderer and tolerant tool-call comparator as the trainer, with
both eos tokens (</s> and <|im_end|>) so generation stops at the turn boundary. Runs
no-think and think modes. This is a development signal, not a task-success benchmark.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "minicpm5-1b-lora24"))
import data_contract as dc  # noqa: E402


def eos_ids(tokenizer) -> list[int]:
    ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
    return sorted(i for i in ids if isinstance(i, int) and i >= 0)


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


CONTROL_TOKEN_RE = re.compile(r"<\|im_(?:start|end)\|>|<s>|</s>|<unk>|<\|im_sep\|>")


def generate(tokenizer, model, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids(tokenizer),
            use_cache=True,
        )
    # The MiniCPM tokenizer treats <function> and <param> as special tokens. Decode them
    # (skip_special_tokens=False) and strip only role/control tokens, as train_sft.py does.
    raw = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    return CONTROL_TOKEN_RE.sub("", raw).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--config", default=str(ROOT / "training" / "allagash-lora24" / "config.json"))
    ap.add_argument("--data-dir", default="/workspace/data/allagash-sft")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["no_think", "think"], default="no_think")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rows = dc.read_jsonl(Path(args.data_dir) / cfg["data"]["val"])[0]
    rows = [r for r in rows if r.get("meta", {}).get("kind") == "next_action"]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[: args.n]
    tokenizer, model = load(args.model, args.adapter)
    results = []
    counts = {"n": 0, "parse_ok": 0, "name_match": 0, "args_match": 0, "exact": 0}
    for row in rows:
        first = next(i for i, m in enumerate(row["messages"]) if m.get("role") == "assistant")
        prompt, _ = dc.render_prompt_for_generation(row, tokenizer, enable_thinking=(args.mode == "think"))
        generated = generate(tokenizer, model, prompt, args.max_new_tokens)
        gold = row["messages"][first]
        res = dc.compare_next_action(gold, generated)
        results.append({"id": row["id"], "app": row.get("meta", {}).get("app"), "generated": generated,
                        "gold": {"content": gold.get("content", ""), "tool_calls": gold.get("tool_calls") or []},
                        **res})
        counts["n"] += 1
        for key in ("parse_ok", "name_match", "args_match", "exact"):
            counts[key] += bool(res.get(key))
        print(row["id"], res.get("parsed_tool_names"), "exact", res.get("exact"), flush=True)
    summary = {
        "n": counts["n"], "mode": args.mode, "adapter": args.adapter,
        "parse_rate": counts["parse_ok"] / max(1, counts["n"]),
        "name_rate": counts["name_match"] / max(1, counts["n"]),
        "args_rate": counts["args_match"] / max(1, counts["n"]),
        "exact_rate": counts["exact"] / max(1, counts["n"]),
        **{k: counts[k] for k in ("parse_ok", "name_match", "args_match", "exact")},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("next-action summary", json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
