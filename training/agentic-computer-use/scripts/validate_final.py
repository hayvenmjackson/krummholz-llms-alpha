"""Validate the shipped train.jsonl, val.jsonl and samples.jsonl against agentic-sft-v1.

Uses the trainer's data_contract.py (path via --contract-dir), the pinned MiniCPM5-1B
tokenizer, and a PII scan over message content and tool arguments.

Usage:
  python scripts/validate_final.py --contract-dir C:\\Users\\hayve\\OneDrive\\Documents\\deepseek-harness\\default-workspace\\worktrees\\minicpm5-agentic-sft\\training\\minicpm5-1b-lora24
Writes logs/final_validation.json and logs/final_stats.json. Never modifies the data files.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE10 = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)")
SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def texts(row: dict) -> str:
    out = []
    for m in row["messages"]:
        for k in ("content", "reasoning_content"):
            if isinstance(m.get(k), str):
                out.append(m[k])
        for c in m.get("tool_calls") or []:
            for v in (c.get("function") or {}).get("arguments", {}).values():
                if isinstance(v, str):
                    out.append(v)
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contract-dir", required=True)
    ap.add_argument("--tokenizer-dir", default=r"C:\Users\hayve\Models\MiniCPM5-1B\hf")
    ap.add_argument("--max-seq-length", type=int, default=4096)
    args = ap.parse_args()
    sys.path.insert(0, args.contract_dir)
    import data_contract as dc  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, trust_remote_code=False)
    rows = {}
    result = {}
    for split in ("train", "val"):
        rs, parse_errors = dc.read_jsonl(ROOT / f"{split}.jsonl")
        rows[split] = rs
        errs, warns, toks = 0, 0, []
        overlong = 0
        for r in rs:
            e, w = dc.validate_row(r, expected_split=split, require_meta=True, require_tools=True)
            errs += len(e)
            warns += len(w)
            enc = dc.encode_row(r, tok, args.max_seq_length)
            toks.append(enc["n_tokens"])
            overlong += int(enc["overlong"])
        result[split] = {
            "rows": len(rs), "parse_errors": parse_errors, "errors": errs, "warnings": warns,
            "min_tokens": min(toks), "mean_tokens": round(sum(toks) / len(toks), 1), "max_tokens": max(toks),
            "overlong": overlong, "bytes": (ROOT / f"{split}.jsonl").stat().st_size,
            "sha256": sha256_file(ROOT / f"{split}.jsonl"),
            "unique_content": len({dc.content_hash(r) for r in rs}),
            "pii": {
                "email_rows": sum(1 for r in rs if EMAIL.search(texts(r))),
                "phone10_rows": sum(1 for r in rs if PHONE10.search(texts(r))),
                "ssn_rows": sum(1 for r in rs if SSN.search(texts(r))),
                "rows_with_568441231": sum(1 for r in rs if "568441231" in texts(r)),
            },
        }
    tr = [dc.content_hash(r) for r in rows["train"]]
    va = [dc.content_hash(r) for r in rows["val"]]
    result["leakage"] = {
        "content_overlap": len(set(tr) & set(va)),
        "task_id_overlap": len({r["meta"].get("task_id") for r in rows["train"]} & {r["meta"].get("task_id") for r in rows["val"]}),
        "trajectory_id_overlap": len({r["meta"].get("trajectory_id") for r in rows["train"]} & {r["meta"].get("trajectory_id") for r in rows["val"]}),
    }
    for split in ("train", "val"):
        rs = rows[split]
        result[split]["composition"] = {
            k: dict(collections.Counter(str(r["meta"].get(k)) for r in rs))
            for k in ("kind", "training_slice", "judged_behaviour", "outcome", "candidate_origin", "app")
        }
        result[split]["tool_calls"] = dict(collections.Counter(a for r in rs for a in r["meta"].get("actions", [])))
    result["samples"] = {"rows": sum(1 for _ in (ROOT / "samples.jsonl").open(encoding="utf-8"))}
    (ROOT / "logs" / "final_validation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "logs" / "final_stats.json").write_text(json.dumps({
        "generated_at": "2026-12-27",
        "schema": "agentic-sft-v1",
        "files": {s: {"rows": result[s]["rows"], "bytes": result[s]["bytes"], "sha256": result[s]["sha256"]} for s in ("train", "val")} | {
            "samples": {"rows": result["samples"]["rows"], "bytes": (ROOT / "samples.jsonl").stat().st_size, "sha256": sha256_file(ROOT / "samples.jsonl")}
        },
        "train": result["train"]["composition"] | {"actions": result["train"]["tool_calls"], "assistant_tool_calls": sum(result["train"]["tool_calls"].values())},
        "val": result["val"]["composition"] | {"actions": result["val"]["tool_calls"], "assistant_tool_calls": sum(result["val"]["tool_calls"].values())},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("train", "val", "leakage")}, indent=1, ensure_ascii=False)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
