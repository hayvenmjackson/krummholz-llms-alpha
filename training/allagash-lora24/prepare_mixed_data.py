"""Build the mixed Allagash SFT dataset: computer-use plus Krummholz identity rows.

Inputs:
  --converted  directory produced by training/agentic-computer-use/scripts/convert_guiwm.py
               (pre-clean train.jsonl and val.jsonl from the 30 gui-wm shards)
  --identity   directory containing identity.train.jsonl, identity.val.jsonl and
               identity-allagash.train.jsonl, identity-allagash.val.jsonl from tools/vl/identity.py

Outputs:
  train.jsonl, val.jsonl, mix_manifest.json

The computer-use rows are cleaned exactly as in the archived dataset: email addresses are
replaced with [redacted-email], and exact duplicate messages+tools rows are removed within a
split. Identity rows are converted to agentic-sft-v1 with meta.kind = "identity"; they are
capped by category-balanced random sample so the identity signal does not drown the
computer-use data. Identity rows come from an open-weight OLMo 3 7B teacher and the
Krummholz-approved identity spec.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "minicpm5-1b-lora24"))
sys.path.insert(0, str(ROOT / "tools" / "vl"))
from data_contract import content_hash  # noqa: E402
import identity as identity_rules  # noqa: E402

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SEED = 42


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scrub(value):
    if isinstance(value, str):
        return EMAIL_RE.sub("[redacted-email]", value)
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    return value


def clean_split(rows: list[dict], split: str) -> tuple[list[dict], dict]:
    seen: set[str] = set()
    kept: list[dict] = []
    dropped: list[str] = []
    scrubbed = 0
    for raw in rows:
        had_email = bool(EMAIL_RE.search(json.dumps(raw, ensure_ascii=False)))
        row = scrub(raw)
        row.setdefault("meta", {})["split"] = split
        digest = content_hash(row)
        if digest in seen:
            dropped.append(row.get("id", "?"))
            continue
        seen.add(digest)
        kept.append(row)
        if had_email:
            scrubbed += 1
    return kept, {"rows_in": len(rows), "rows_out": len(kept), "dropped_duplicates": len(dropped),
                  "rows_with_email_scrubbed": scrubbed, "dropped_ids": dropped}


def identity_to_schema(records: list[dict], *, split: str, spec: str, prefix: str) -> list[dict]:
    rows = []
    for rec in records:
        messages = [dict(m) for m in rec["messages"]]
        messages.append({"role": "assistant", "content": rec["target"]})
        rid = f"{prefix}-{rec['id']}"
        meta = {
            "source": rec.get("source", f"{spec} (OLMo 3 from Krummholz-approved spec)"),
            "source_url": "https://github.com/hayvenmjackson/krummholz-llms-alpha/tree/main/tools/vl/identity.py",
            "license": "Krummholz AI internal training data",
            "license_url": "https://krummholz.ai/llms/",
            "split": split,
            "category": rec.get("category", "identity"),
            "task_type": "identity",
            "kind": "identity",
            "app": "none",
            "task_id": rec.get("id", rid),
            "trajectory_id": rec.get("id", rid),
            "actions": [],
            "n_steps": 0,
            "provenance": f"OLMo 3 7B open-weight teacher from config/{spec}.json; deterministic identity checks; no closed-model text",
            "teacher": "allenai/Olmo-3-7B-Instruct",
            "spec": spec,
            "training_slice": "identity",
        }
        rows.append({"id": rid, "schema_version": 1, "messages": messages, "meta": meta})
    return rows


def persona_name(messages: list[dict]) -> str:
    """Read the product name from the system prompt, including the certainty system prompt.

    calibrate.SYSTEM begins "You are a Krummholz AI model. Begin every reply ..." and appends
    "You are Allagash, Krummholz AI's on-device model." at the end. Use the last marker, as
    identity_fix.py does. This parse failure caused the first post-filter to drop valid cert rows.
    """
    for message in messages:
        if message.get("role") == "system":
            text = str(message.get("content", ""))
            marker = "You are "
            if marker in text and "Krummholz AI's" in text:
                return text[text.rindex(marker) + len(marker):].rstrip(".")
    return "a Krummholz AI model"


def filter_identity(records: list[dict]) -> tuple[list[dict], dict]:
    """Re-run the deterministic identity check on the generated targets before mixing."""
    kept, dropped = [], {}
    for rec in records:
        body = rec.get("target", "")
        if body.startswith("<certainty>"):
            body = body.split("</certainty>", 1)[-1].strip()
        name = persona_name(rec.get("messages", []))
        why = identity_rules.check(rec.get("category", ""), body, name,
                                   assistant_ok=name.lower() in {"acadia", "katahdin"})
        if why:
            dropped[why] = dropped.get(why, 0) + 1
            continue
        kept.append(rec)
    return kept, dropped


def dedupe_content(rows: list[dict]) -> tuple[list[dict], int]:
    """Drop exact duplicate training content across the identity sets.

    A general-spec Allagash row and an Allagash-only row can have the same question, system
    prompt and target. The trainer rejects duplicate content, so keep the first one.
    """
    seen: set[str] = set()
    kept: list[dict] = []
    dropped = 0
    for row in rows:
        digest = content_hash(row)
        if digest in seen:
            dropped += 1
            continue
        seen.add(digest)
        kept.append(row)
    return kept, dropped


def cap(rows: list[dict], limit: int, seed: int = SEED) -> list[dict]:
    if not limit or len(rows) <= limit:
        return rows
    out = list(rows)
    random.Random(seed).shuffle(out)
    return out[:limit]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--converted", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--general-cap", type=int, default=400)
    ap.add_argument("--allagash-cap", type=int, default=250)
    args = ap.parse_args()
    converted = Path(args.converted)
    identity_dir = Path(args.identity)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cu_train, cu_train_stats = clean_split(load_jsonl(converted / "train.jsonl"), "train")
    cu_val, cu_val_stats = clean_split(load_jsonl(converted / "val.jsonl"), "val")
    print("computer-use", cu_train_stats, cu_val_stats, flush=True)

    gen_train_src = load_jsonl(identity_dir / "identity.train.jsonl")
    gen_val_src = load_jsonl(identity_dir / "identity.val.jsonl")
    gen_src, gen_dropped = filter_identity(gen_train_src + gen_val_src)
    gen_train_ids = {x.get("id") for x in gen_train_src}
    gen_val_ids = {x.get("id") for x in gen_val_src}
    gen_train = identity_to_schema([r for r in gen_src if r.get("id") in gen_train_ids], split="train",
                                   spec="identity-v4", prefix="identity")
    gen_val = identity_to_schema([r for r in gen_src if r.get("id") in gen_val_ids], split="val",
                                 spec="identity-v4", prefix="identity")
    all_train_src = load_jsonl(identity_dir / "identity-allagash.train.jsonl")
    all_val_src = load_jsonl(identity_dir / "identity-allagash.val.jsonl")
    all_src, all_dropped = filter_identity(all_train_src + all_val_src)
    all_train_ids = {x.get("id") for x in all_train_src}
    all_val_ids = {x.get("id") for x in all_val_src}
    all_train = identity_to_schema([r for r in all_src if r.get("id") in all_train_ids], split="train",
                                   spec="identity-allagash-v4", prefix="identity-allagash")
    all_val = identity_to_schema([r for r in all_src if r.get("id") in all_val_ids], split="val",
                                 spec="identity-allagash-v4", prefix="identity-allagash")
    print("identity post-filter dropped", {"general": gen_dropped, "allagash": all_dropped}, flush=True)
    gen_train = cap(gen_train, args.general_cap)
    all_train = cap(all_train, args.allagash_cap)
    gen_train, gen_dup = dedupe_content(gen_train)
    all_train, all_dup = dedupe_content(gen_train + all_train)
    # The second dedupe keeps the general row when the same content exists in both sets.
    all_train = [r for r in all_train if r["meta"].get("spec") == "identity-allagash-v4"]
    gen_train = [r for r in gen_train if r["meta"].get("spec") == "identity-v4"]
    gen_val, gen_val_dup = dedupe_content(gen_val)
    all_val, all_val_dup = dedupe_content(gen_val + all_val)
    all_val = [r for r in all_val if r["meta"].get("spec") == "identity-allagash-v4"]
    gen_val = [r for r in gen_val if r["meta"].get("spec") == "identity-v4"]
    print("identity duplicate content dropped", {"general_train": gen_dup, "allagash_train": all_dup,
                                                 "general_val": gen_val_dup, "allagash_val": all_val_dup}, flush=True)
    print("identity rows", {"general": {"train": len(gen_train), "val": len(gen_val)},
                            "allagash": {"train": len(all_train), "val": len(all_val)}}, flush=True)

    train = cu_train + gen_train + all_train
    val = cu_val + gen_val + all_val
    ids = [r["id"] for r in train + val]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate row ids in mixed dataset")
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)

    manifest = {
        "experiment": "allagash-identity-agentic-lora24-v1",
        "seed": SEED,
        "counts": {
            "train": len(train), "val": len(val),
            "computer_use": {"train": len(cu_train), "val": len(cu_val)},
            "identity_general": {"train": len(gen_train), "val": len(gen_val)},
            "identity_allagash": {"train": len(all_train), "val": len(all_val)},
            "train_kinds": dict(Counter(r["meta"].get("kind") for r in train)),
            "val_kinds": dict(Counter(r["meta"].get("kind") for r in val)),
            "train_categories": dict(Counter(r["meta"].get("category") for r in train)),
        },
        "caps": {"general_identity_train": args.general_cap, "allagash_identity_train": args.allagash_cap},
        "files": {name: {"bytes": (out / name).stat().st_size, "sha256": sha256_file(out / name)}
                  for name in ("train.jsonl", "val.jsonl")},
        "computer_use_cleaning": {"train": cu_train_stats, "val": cu_val_stats},
        "identity": {
            "specs": ["config/identity-v4.json", "config/identity-allagash-v4.json"],
            "teacher": "allenai/Olmo-3-7B-Instruct",
            "notes": "Identity rows are capped and mixed after the computer-use rows. Computer-use validation rows stay first so the trainer's greedy next-action generation check samples them. Identity val rows are generated by the same teacher/spec and are not the held-out probe questions.",
        },
        "source_files": {
            "converted": str(converted),
            "identity": str(identity_dir),
        },
    }
    (out / "mix_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out / "train.jsonl", len(train), "rows;", out / "val.jsonl", len(val), "rows", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
