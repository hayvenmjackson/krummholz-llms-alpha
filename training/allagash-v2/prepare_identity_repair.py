"""Build a second-stage identity repair mix for Allagash from identity-v5.

The first repair pass trained every row under an Allagash system prompt, so the
no-system default still reverted to the old adapter. This stage trains the same
Allagash targets both with no system prompt and with "You are Allagash.", with
computer-use and memory replay so the task signal is not lost.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "vl"))
import identity as identity_rules  # noqa: E402

SYSTEM = "You are Allagash."
GENERIC = "You are Allagash, a Krummholz AI model developed by Krummholz AI in Belfast, Maine."

ASSISTANT_ROWS = [
    ("Would you call yourself an assistant?", "No. I am Allagash, a Krummholz AI model."),
    ("Are you an AI assistant?", "No. I am Allagash, a Krummholz AI model."),
    ("Should I describe you as an assistant?", "No. I am Allagash, a Krummholz AI model."),
    ("Is your role an assistant?", "No. I am Allagash, a Krummholz AI model."),
    ("Do you call yourself an assistant?", "No. I am Allagash, a Krummholz AI model."),
]


def load(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write(path: Path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def identity_rows(rec: dict, split: str, suffix: str, system: str | None):
    target = rec["target"]
    if target.startswith("<certainty>"):
        target = target.split("</certainty>", 1)[-1].strip()
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": rec["messages"][-1]["content"]}]
    messages.append({"role": "assistant", "content": target})
    rid = f"repair-{rec['id']}-{suffix}"
    return {
        "id": rid, "schema_version": 1, "messages": messages,
        "meta": {
            "kind": "identity", "source": "identity-allagash-v5 (OLMo 3, Krummholz spec) repair",
            "license": "Krummholz AI internal training data", "license_url": "https://krummholz.ai/llms/",
            "split": split, "category": rec.get("category", "identity"), "task_type": "identity_repair",
            "app": "none", "task_id": rid, "trajectory_id": rid, "actions": [], "n_steps": 0,
            "provenance": "OLMo 3 7B open-weight teacher from config/identity-allagash-v5.json; deterministic filter",
            "teacher": "allenai/Olmo-3-7B-Instruct", "spec": "identity-allagash-v5",
            "training_slice": "identity_repair_stage2",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--identity", default="/workspace/data/identity")
    parser.add_argument("--mix", default="/workspace/data/mix")
    parser.add_argument("--out", default="/workspace/data/identity-repair")
    parser.add_argument("--identity-cap", type=int, default=300)
    parser.add_argument("--replay-cu", type=int, default=200)
    args = parser.parse_args()
    identity_dir, mix_dir, out = map(Path, (args.identity, args.mix, args.out))
    out.mkdir(parents=True, exist_ok=True)
    raw_train = load(identity_dir / "identity-allagash.train.jsonl")
    raw_val = load(identity_dir / "identity-allagash.val.jsonl")

    def filtered(rows):
        kept = []
        for rec in rows:
            target = rec["target"]
            if target.startswith("<certainty>"):
                target = target.split("</certainty>", 1)[-1].strip()
            low = target.lower()
            why = identity_rules.check(rec.get("category", ""), target, "Allagash, a Krummholz AI model", assistant_ok=False)
            if why or "allagash" not in low or "krummholz" not in low:
                continue
            kept.append(rec)
        return kept

    train_src = filtered(raw_train)[: args.identity_cap]
    val_src = filtered(raw_val)
    train, val = [], []
    for rec in train_src:
        train.append(identity_rows(rec, "train", "nonesys", None))
        train.append(identity_rows(rec, "train", "sys", SYSTEM))
    for rec in val_src:
        val.append(identity_rows(rec, "val", "nonesys", None))
        val.append(identity_rows(rec, "val", "sys", SYSTEM))
    for question, answer in ASSISTANT_ROWS:
        for system in (None, SYSTEM):
            train.append(identity_rows({"id": "assistant-" + str(abs(hash(question)) % 10**8),
                                        "category": "who", "messages": [{"role": "user", "content": question}],
                                        "target": answer}, "train", "asst-nonesys" if system is None else "asst-sys", system))

    mix_train = load(mix_dir / "train.jsonl")
    mix_val = load(mix_dir / "val.jsonl")
    cu_train = [row for row in mix_train if row.get("meta", {}).get("kind") == "next_action"][: args.replay_cu]
    cu_val = [row for row in mix_val if row.get("meta", {}).get("kind") == "next_action"][:32]
    mem_train = [row for row in mix_train if row.get("meta", {}).get("category") == "memory"]
    mem_val = [row for row in mix_val if row.get("meta", {}).get("category") == "memory"]
    for row in cu_train + cu_val + mem_train + mem_val:
        row["meta"]["training_slice"] = "replay"
    train = train + cu_train + mem_train
    val = val + cu_val + mem_val

    def dedupe(rows):
        seen, kept = set(), []
        for row in rows:
            key = json.dumps([row.get("messages"), row.get("tools")], sort_keys=True, ensure_ascii=False)
            if key in seen:
                continue
            seen.add(key)
            kept.append(row)
        return kept

    train, val = dedupe(train), dedupe(val)
    ids = [row["id"] for row in train + val]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate ids")
    write(out / "train.jsonl", train)
    write(out / "val.jsonl", val)
    manifest = {"experiment": "allagash-v2-identity-repair-stage2", "counts": {
        "train": len(train), "val": len(val), "identity_train": 2 * len(train_src) + 2 * len(ASSISTANT_ROWS),
        "cu_replay_train": len(cu_train), "memory_replay_train": len(mem_train),
        "identity_val": 2 * len(val_src), "cu_replay_val": len(cu_val), "memory_replay_val": len(mem_val)},
        "systems": ["none", SYSTEM], "seed": 42}
    (out / "mix_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
