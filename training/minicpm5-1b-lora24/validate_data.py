"""Validate and adapt the agentic computer-use SFT data for MiniCPM5-1B.

Checks:
  - JSONL parse and agentic-sft-v1 schema (ids, roles, tool calls, tool responses, meta)
  - train/val split hygiene (duplicate ids, content overlap, task and trajectory overlap)
  - rendered prompt round-trip through the official MiniCPM5 chat template (real tokenizer)
  - assistant-only label spans and tool-call XML round-trip
  - token length distribution against max_seq_length, overlong rows and drop counts
  - class, task, tool and action coverage; source/license/provenance coverage
  - light PII signals for review (not a redaction tool)

Outputs a JSON report and a Markdown summary. With --write-lock it writes the
hash lock that train_sft.py enforces. With --write-ready it writes canonical
JSONL rows (valid rows only, overlong rows dropped) plus a manifest.

Usage (PowerShell, from the worktree root):
  python training/minicpm5-1b-lora24/validate_data.py `
    --data-dir C:\\Users\\hayve\\DATASETS\\agentic-computer-use `
    --tokenizer-dir C:\\Users\\hayve\\Models\\MiniCPM5-1B\\hf `
    --report training/minicpm5-1b-lora24/reports/data-validation.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_contract as dc  # noqa: E402

DEFAULT_CONFIG = HERE / "config.json"
DEFAULT_REPORT = HERE / "reports" / "data-validation.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the agentic computer-use SFT data against the MiniCPM5 template.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Experiment config (default: config.json beside this script).")
    parser.add_argument("--data-dir", default=None, help="Directory containing train.jsonl and val.jsonl (default: config data.dir).")
    parser.add_argument("--train-file", default=None, help="Train JSONL filename or path (default: config data.train).")
    parser.add_argument("--val-file", default=None, help="Val JSONL filename or path (default: config data.val).")
    parser.add_argument("--tokenizer-dir", default=None, help="Local model/tokenizer directory (default: config model.local_dir).")
    parser.add_argument("--max-seq-length", type=int, default=None, help="Max sequence length (default: config max_seq_length).")
    parser.add_argument("--report", default=str(DEFAULT_REPORT), help="JSON report path.")
    parser.add_argument("--no-markdown", action="store_true", help="Do not write the Markdown summary next to the JSON report.")
    parser.add_argument("--no-tokenize", action="store_true", help="Skip tokenizer, template and length checks.")
    parser.add_argument("--ignore-model-hashes", action="store_true", help="Do not fail when tokenizer/template hashes differ from the pinned model.")
    parser.add_argument("--write-ready", default=None, help="Write canonical ready JSONL files and manifest.json into this directory.")
    parser.add_argument("--write-lock", default=None, help="Write the train/val hash lock accepted by train_sft.py.")
    parser.add_argument("--dump-rendered", type=int, default=0, help="Write the first N rendered prompts per split for manual inspection.")
    parser.add_argument("--dump-dir", default=None, help="Directory for --dump-rendered (default: report directory / rendered).")
    parser.add_argument("--max-rows", type=int, default=0, help="Validate only the first N rows per split (debugging; 0 = all).")
    parser.add_argument("--fail-on-warnings", action="store_true", help="Exit nonzero when there are warnings.")
    parser.add_argument("--force", action="store_true", help="Allow --write-lock even when errors exist.")
    return parser.parse_args(argv)


def local_now() -> tuple[str, str]:
    now = datetime.now().astimezone()
    return now.isoformat(timespec="seconds"), now.astimezone().strftime("%Y-%m-%d %H:%M %Z")


def resolve_path(base: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else (base / path)


def cap_list(items: list, limit: int) -> tuple[list, bool]:
    return items[:limit], len(items) > limit


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_tokenizer(tokenizer_dir: Path, config: dict, ignore_hashes: bool, errors: list[str], checks: list[dict]):
    """Load the real tokenizer and verify pinned hashes. Returns (tokenizer, info)."""
    info = {"dir": str(tokenizer_dir), "loaded": False}
    tokenizer_json = tokenizer_dir / "tokenizer.json"
    template_file = tokenizer_dir / "chat_template.jinja"
    if not tokenizer_json.exists():
        errors.append(f"tokenizer: {tokenizer_json} not found")
        return None, info
    info["tokenizer.json"] = {"bytes": tokenizer_json.stat().st_size, "sha256": dc.sha256_file(tokenizer_json)}
    info["chat_template.jinja"] = (
        {"bytes": template_file.stat().st_size, "sha256": dc.sha256_file(template_file)} if template_file.exists() else None
    )
    expected = (config.get("model") or {}).get("expected_sha256") or {}
    mismatches = []
    for name in ("tokenizer.json", "chat_template.jinja"):
        actual = info.get(name)
        if actual and name in expected and actual["sha256"] != expected[name]:
            mismatches.append({"file": name, "expected": expected[name], "actual": actual["sha256"]})
    info["hash_mismatches"] = mismatches
    if mismatches and not ignore_hashes:
        for item in mismatches:
            errors.append(f"tokenizer: {item['file']} sha256 {item['actual']} does not match pinned {item['expected']}")
    checks.append({
        "name": "tokenizer_matches_pinned_revision",
        "status": "fail" if mismatches and not ignore_hashes else ("warn" if mismatches else "pass"),
        "detail": "tokenizer.json and chat_template.jinja match config expected_sha256" if not mismatches else str(mismatches),
    })
    try:
        from transformers import AutoTokenizer
    except Exception as exc:  # noqa: BLE001
        errors.append(f"tokenizer: cannot import transformers: {exc}")
        return None, info
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True, trust_remote_code=False, use_fast=True)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"tokenizer: failed to load from {tokenizer_dir}: {exc}")
        return None, info
    info["loaded"] = True
    info["class"] = type(tokenizer).__name__
    info["bos_token"] = tokenizer.bos_token
    info["eos_token"] = tokenizer.eos_token
    info["pad_token"] = tokenizer.pad_token
    info["special_tokens"] = {
        token: tokenizer.convert_tokens_to_ids(token)
        for token in ("<|im_start|>", "<|im_end|>", "<s>", "</s>", "<tool_response>", "<function")
        if tokenizer.convert_tokens_to_ids(token) is not None
    }
    info["chat_template_sha256"] = dc.sha256_text(tokenizer.chat_template or "")
    if not tokenizer.chat_template:
        errors.append("tokenizer: no chat template is attached; the official MiniCPM5 template is required")
    return tokenizer, info


def analyze_rows(rows: list[dict], tokenizer, max_seq_length: int, split: str, *, dump_dir: Path | None = None,
                 dump_limit: int = 0) -> tuple[dict, list[dict], list[dict]]:
    """Run tokenizer/template/length/PII checks. Returns (stats, errors, rendered_samples)."""
    stats: dict = {
        "rows": len(rows),
        "tokenized": tokenizer is not None,
        "render_errors": [],
        "template": {
            "rows_rendered": 0,
            "assistant_spans_checked": 0,
            "tool_calls_expected": 0,
            "tool_calls_rendered": 0,
            "tool_call_roundtrip_mismatches": [],
            "tool_responses_expected": 0,
            "tool_responses_rendered": 0,
            "reasoning_turns": 0,
            "think_blocks_in_assistant_spans": 0,
            "finish_tool_turns": 0,
        },
        "lengths": {},
        "pii": {"rows_with_email": 0, "rows_with_phone": 0, "rows_with_ssn": 0, "examples": []},
    }
    errors: list[dict] = []
    rendered_samples: list[dict] = []
    if tokenizer is None:
        return stats, errors, rendered_samples

    token_counts: list[int] = []
    supervised_counts: list[int] = []
    assistant_turn_counts: list[int] = []
    char_counts: list[int] = []
    overlong_ids: list[str] = []
    per_row: list[dict] = []

    for row in rows:
        row_id = str(row.get("id", "<missing-id>"))
        messages = row.get("messages") or []
        assistant_messages = [m for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
        expected_calls = sum(len(m.get("tool_calls") or []) for m in assistant_messages)
        expected_tool_messages = sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "tool")
        expected_reasoning = sum(1 for m in assistant_messages if m.get("reasoning_content"))
        stats["template"]["tool_calls_expected"] += expected_calls
        stats["template"]["tool_responses_expected"] += expected_tool_messages
        stats["template"]["reasoning_turns"] += expected_reasoning
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "assistant" and message.get("tool_calls"):
                for call in message["tool_calls"]:
                    name = ((call or {}).get("function") or {}).get("name") if isinstance(call, dict) else None
                    if name in dc.FINISH_TOOL_NAMES:
                        stats["template"]["finish_tool_turns"] += 1
        try:
            encoded = dc.encode_row(row, tokenizer, max_seq_length, keep_text=True)
        except dc.DataContractError as exc:
            stats["render_errors"].append({"id": row_id, "error": str(exc)})
            errors.append({"id": row_id, "error": f"render/encode: {exc}"})
            continue
        stats["template"]["rows_rendered"] += 1
        text = encoded.pop("text")
        token_counts.append(encoded["n_tokens"])
        supervised_counts.append(encoded["n_supervised"])
        assistant_turn_counts.append(encoded["n_assistant_turns"])
        char_counts.append(len(text))
        if encoded["overlong"]:
            overlong_ids.append(row_id)
        per_row.append({"id": row_id, "tokens": encoded["n_tokens"], "supervised": encoded["n_supervised"]})

        # Span-level checks: tool XML appears once per call, inside assistant spans only.
        span_texts = [text[start:end] for start, end in dc.assistant_spans(text)]
        stats["template"]["assistant_spans_checked"] += len(span_texts)
        if len(span_texts) != len(assistant_messages):
            errors.append({"id": row_id, "error": f"template produced {len(span_texts)} assistant spans for {len(assistant_messages)} assistant turns"})
        for message, span_text in zip(assistant_messages, span_texts):
            calls = message.get("tool_calls") or []
            parsed, parse_errors = dc.parse_tool_calls(span_text)
            stats["template"]["tool_calls_rendered"] += len(parsed)
            stats["template"]["think_blocks_in_assistant_spans"] += span_text.count("<think>")
            if calls:
                gold_names = [c["function"]["name"] for c in calls]
                parsed_names = [c["name"] for c in parsed]
                roundtrip_ok = parsed_names == gold_names and len(parsed) == len(calls) and not parse_errors
                if roundtrip_ok:
                    roundtrip_ok = all(
                        dc.args_equal(parsed_call["arguments"], gold_call["function"]["arguments"])
                        for parsed_call, gold_call in zip(parsed, calls)
                    )
                if not roundtrip_ok:
                    stats["template"]["tool_call_roundtrip_mismatches"].append({
                        "id": row_id,
                        "gold": gold_names,
                        "parsed": parsed_names,
                        "parse_errors": parse_errors,
                    })
                    errors.append({"id": row_id, "error": f"tool-call round-trip mismatch: gold {gold_names}, parsed {parsed_names}, errors {parse_errors}"})
            elif "<function" in span_text:
                errors.append({"id": row_id, "error": "assistant span without tool_calls contains <function XML"})
        tool_responses_rendered = text.count("<tool_response>")
        stats["template"]["tool_responses_rendered"] += tool_responses_rendered
        if tool_responses_rendered != expected_tool_messages:
            errors.append({"id": row_id, "error": f"rendered {tool_responses_rendered} tool responses for {expected_tool_messages} tool messages"})

        # PII signals, for review only.
        joined = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
        signals = dc.pii_signals(joined)
        for key in ("email", "phone", "ssn"):
            if signals[key]:
                stats["pii"][f"rows_with_{key}"] += 1
                if len(stats["pii"]["examples"]) < 10:
                    stats["pii"]["examples"].append({"id": row_id, "kind": key, "examples": signals[key]})

        if dump_dir is not None and len(rendered_samples) < dump_limit:
            dump_dir.mkdir(parents=True, exist_ok=True)
            target = dump_dir / f"{split}-{row_id}.txt"
            target.write_text(text, encoding="utf-8")
            rendered_samples.append({"id": row_id, "path": str(target), "chars": len(text)})

    stats["template"]["tool_call_roundtrip_mismatches"] = cap_list(stats["template"]["tool_call_roundtrip_mismatches"], 20)[0]
    stats["lengths"] = {
        "tokens": dc.length_stats(token_counts),
        "supervised_tokens": dc.length_stats(supervised_counts),
        "assistant_turns": dc.length_stats(assistant_turn_counts),
        "characters": dc.length_stats(char_counts),
        "histogram_tokens": dc.length_histogram(token_counts),
        "over_max_rows": len(overlong_ids),
        "over_max_ids": cap_list(overlong_ids, 50)[0],
        "over_max_pct": round(100.0 * len(overlong_ids) / len(rows), 2) if rows else 0.0,
        "max_seq_length": max_seq_length,
        "total_tokens": sum(token_counts),
        "total_supervised_tokens": sum(supervised_counts),
        "mean_tokens_per_row": round(sum(token_counts) / len(token_counts), 1) if token_counts else None,
    }
    return stats, errors, rendered_samples


def build_markdown(report: dict) -> str:
    lines: list[str] = []
    summary = report["summary"]
    lines.append("# Agentic computer-use data validation")
    lines.append("")
    lines.append(f"Generated: {report['generated_at_local']} (local time). Contract: `{report['contract']}`.")
    lines.append("")
    lines.append(f"**Status: {summary['status'].upper()}**. Rows: train {summary['train_rows']}, val {summary['val_rows']}. "
                 f"Errors: {summary['errors']}, warnings: {summary['warnings']}. "
                 f"Overlong rows dropped at {report['max_seq_length']}: train {summary['train_over_max']}, val {summary['val_over_max']}.")
    lines.append("")
    lines.append("## Inputs")
    lines.append("")
    lines.append("| Split | File | Rows | Bytes | SHA-256 |")
    lines.append("| --- | --- | ---: | ---: | --- |")
    for split in ("train", "val"):
        item = report["data"][split]
        lines.append(f"| {split} | `{item['path']}` | {item['rows']} | {item['bytes']} | `{item['sha256']}` |")
    lines.append("")
    lines.append(f"Tokenizer: `{report['tokenizer'].get('dir')}`, tokenizer.json `{(report['tokenizer'].get('tokenizer.json') or {}).get('sha256')}`, "
                 f"template `{(report['tokenizer'].get('chat_template.jinja') or {}).get('sha256')}`.")
    lines.append("")
    lines.append("## Length distribution (tokens, real tokenizer)")
    lines.append("")
    lines.append("| Split | n | mean | p50 | p90 | p95 | p99 | max | over max | dropped % |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for split in ("train", "val"):
        lengths = report["lengths"][split]
        stats = lengths["tokens"]
        lines.append(
            f"| {split} | {stats['n']} | {stats['mean']} | {stats['p50']} | {stats['p90']} | {stats['p95']} | {stats['p99']} | {stats['max']} | "
            f"{lengths['over_max_rows']} | {lengths['over_max_pct']} |"
        )
    lines.append("")
    lines.append("Supervised assistant tokens per split (train/val mean): "
                 f"{report['lengths']['train']['supervised_tokens']['mean']} / {report['lengths']['val']['supervised_tokens']['mean']}.")
    lines.append("")
    lines.append("## Coverage")
    lines.append("")
    for split in ("train", "val"):
        cov = report["coverage"][split]
        lines.append(f"### {split}")
        lines.append("")
        for key in ("sources", "licenses", "categories", "task_types", "apps", "provenances", "kinds", "outcomes", "policy_models", "judged_behaviours", "meta_actions", "tool_call_names"):
            value = cov.get(key) or {}
            lines.append(f"- {key}: {json.dumps(value, ensure_ascii=False)}")
        lines.append(f"- rows with tool calls: {cov['rows_with_tool_calls']}; rows text only: {cov['rows_text_only']}; "
                     f"rows with reasoning: {cov['rows_with_reasoning']}; finish tool calls: {cov['finish_tool_calls']}")
        lines.append("")
    lines.append("## Template round-trip")
    lines.append("")
    for split in ("train", "val"):
        tpl = report["template"][split]
        lines.append(f"- {split}: rows rendered {tpl['rows_rendered']}, assistant spans checked {tpl['assistant_spans_checked']}, "
                     f"tool calls rendered/expected {tpl['tool_calls_rendered']}/{tpl['tool_calls_expected']}, "
                     f"tool responses rendered/expected {tpl['tool_responses_rendered']}/{tpl['tool_responses_expected']}, "
                     f"tool-call round-trip mismatches {len(tpl['tool_call_roundtrip_mismatches'])}")
    lines.append("")
    lines.append("## Checks")
    lines.append("")
    for check in report["checks"]:
        lines.append(f"- {check['status'].upper()}: {check['name']} ({check['detail']})")
    lines.append("")
    if report["errors"]:
        lines.append("## Errors")
        lines.append("")
        for item in report["errors"][:50]:
            lines.append(f"- {item.get('split', '?')}/{item.get('id', '?')}: {item.get('error')}")
        lines.append("")
    if report["warnings"]:
        lines.append("## Warnings")
        lines.append("")
        for item in report["warnings"][:50]:
            lines.append(f"- {item.get('split', '?')}/{item.get('id', '?')}: {item.get('warning')}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data_cfg = config.get("data") or {}
    model_cfg = config.get("model") or {}
    base = config_path.parent

    data_dir = Path(args.data_dir).resolve() if args.data_dir else Path(data_cfg.get("dir", "")).resolve()
    train_path = resolve_path(data_dir, args.train_file or data_cfg.get("train", "train.jsonl"))
    val_path = resolve_path(data_dir, args.val_file or data_cfg.get("val", "val.jsonl"))
    tokenizer_dir = Path(args.tokenizer_dir).resolve() if args.tokenizer_dir else Path(model_cfg.get("local_dir", "")).resolve()
    max_seq_length = args.max_seq_length if args.max_seq_length is not None else int(config.get("max_seq_length", 4096))
    overlong_policy = str(config.get("overlong_policy", "drop"))

    created_at, local_label = local_now()
    errors: list[dict] = []
    warnings: list[dict] = []
    checks: list[dict] = []
    report: dict = {
        "generated_at": created_at,
        "generated_at_local": local_label,
        "contract": dc.CONTRACT,
        "config": {"path": str(config_path), "sha256": dc.sha256_file(config_path)},
        "max_seq_length": max_seq_length,
        "overlong_policy": overlong_policy,
        "data_dir": str(data_dir),
        "data": {},
        "tokenizer": {},
        "lengths": {},
        "template": {},
        "coverage": {},
        "checks": checks,
        "errors": [],
        "warnings": [],
        "summary": {},
    }

    if not train_path.exists() or not val_path.exists():
        for label, path in (("train", train_path), ("val", val_path)):
            if not path.exists():
                errors.append({"split": label, "id": "<file>", "error": f"missing {label} file: {path}"})
        report["errors"] = errors
        report["summary"] = {"status": "fail", "errors": len(errors), "warnings": 0, "train_rows": 0, "val_rows": 0,
                             "train_over_max": 0, "val_over_max": 0}
        report_path = Path(args.report).resolve()
        write_json(report_path, report)
        print(f"FAIL: missing input files: {train_path} or {val_path}")
        return 2

    train_rows, train_parse_errors = dc.read_jsonl(train_path)
    val_rows, val_parse_errors = dc.read_jsonl(val_path)
    truncated = False
    if args.max_rows and args.max_rows > 0:
        truncated = len(train_rows) > args.max_rows or len(val_rows) > args.max_rows
        train_rows = train_rows[: args.max_rows]
        val_rows = val_rows[: args.max_rows]
    for label, path, rows, parse_errors in (
        ("train", train_path, train_rows, train_parse_errors),
        ("val", val_path, val_rows, val_parse_errors),
    ):
        report["data"][label] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": dc.sha256_file(path),
            "rows": len(rows),
            "parse_errors": parse_errors,
            "truncated_to_max_rows": truncated,
        }
        for item in parse_errors:
            errors.append({"split": label, "id": f"line {item['line']}", "error": item["error"]})

    if not train_rows:
        errors.append({"split": "train", "id": "<file>", "error": "train split is empty"})
    if not val_rows:
        errors.append({"split": "val", "id": "<file>", "error": "val split is empty"})
    if not train_rows or not val_rows:
        checks.append({"name": "non_empty_splits", "status": "fail", "detail": f"train={len(train_rows)} val={len(val_rows)}"})
    else:
        checks.append({"name": "non_empty_splits", "status": "pass", "detail": f"train={len(train_rows)} val={len(val_rows)}"})

    # Structural, split and coverage checks.
    findings = dc.validate_dataset(train_rows, val_rows)
    schema_errors = [{"split": item.get("split", "?"), "id": item.get("id", "?"), "error": item.get("error")} for item in findings["row_errors"]]
    schema_warnings = [{"split": item.get("split", "?"), "id": item.get("id", "?"), "warning": item.get("warning")} for item in findings["row_warnings"]]
    errors.extend(schema_errors)
    warnings.extend(schema_warnings)
    report["schema"] = {
        "split": findings["split"],
        "leakage": findings["leakage"],
        "duplicates": findings.get("duplicates", {}),
        "errors": findings["errors"],
        "warnings": findings["warnings"],
        "errors_by_split": findings.get("errors_by_split", {}),
        "warnings_by_split": findings.get("warnings_by_split", {}),
    }
    report["coverage"] = findings["coverage"]
    checks.append({
        "name": "schema_and_roles",
        "status": "pass" if findings["errors"] == 0 else "fail",
        "detail": f"{findings['errors']} schema/split error(s), {findings['warnings']} warning(s)",
    })
    leakage = findings["leakage"]
    leakage_count = sum(len(leakage.get(key, [])) for key in ("id_overlap", "content_overlap", "task_id_overlap", "trajectory_id_overlap"))
    checks.append({
        "name": "train_val_leakage",
        "status": "pass" if leakage_count == 0 else "fail",
        "detail": "no id, content, task_id or trajectory_id overlap" if leakage_count == 0 else f"{leakage_count} overlap(s): {json.dumps(leakage, ensure_ascii=False)[:400]}",
    })

    # Turn-level coverage check: every assistant tool call must have rendered XML and vice versa.
    total_assistant = sum(
        1 for rows in (train_rows, val_rows) for row in rows
        if isinstance(row, dict) for message in (row.get("messages") or [])
        if isinstance(message, dict) and message.get("role") == "assistant"
    )
    checks.append({
        "name": "assistant_turns_present",
        "status": "pass" if total_assistant > 0 else "fail",
        "detail": f"{total_assistant} assistant turn(s) across both splits",
    })

    # Tokenizer, template and length checks.
    tokenizer = None
    if args.no_tokenize:
        report["tokenizer"] = {"dir": str(tokenizer_dir), "loaded": False, "skipped": True}
        for split in ("train", "val"):
            report["lengths"][split] = {"tokenized": False, "over_max_rows": 0, "over_max_ids": [], "over_max_pct": 0.0}
            report["template"][split] = {"rows_rendered": 0}
        checks.append({"name": "tokenizer_lengths", "status": "warn", "detail": "skipped with --no-tokenize"})
    else:
        tokenizer, tokenizer_info = load_tokenizer(tokenizer_dir, config, args.ignore_model_hashes, errors, checks)
        report["tokenizer"] = tokenizer_info
        dump_dir = Path(args.dump_dir).resolve() if args.dump_dir else (Path(args.report).resolve().parent / "rendered")
        train_stats, train_errors, train_samples = analyze_rows(
            train_rows, tokenizer, max_seq_length, "train",
            dump_dir=dump_dir if args.dump_rendered else None, dump_limit=args.dump_rendered,
        )
        val_stats, val_errors, val_samples = analyze_rows(
            val_rows, tokenizer, max_seq_length, "val",
            dump_dir=dump_dir if args.dump_rendered else None, dump_limit=args.dump_rendered,
        )
        report["lengths"]["train"] = train_stats["lengths"]
        report["lengths"]["val"] = val_stats["lengths"]
        report["template"]["train"] = train_stats["template"]
        report["template"]["val"] = val_stats["template"]
        report["pii"] = {
            "train": train_stats["pii"],
            "val": val_stats["pii"],
        }
        for split, items in (("train", train_errors), ("val", val_errors)):
            errors.extend({"split": split, **item} for item in items)
        report["rendered_samples"] = {"train": train_samples, "val": val_samples}

        for split in ("train", "val"):
            tpl = report["template"][split]
            roundtrip_ok = (
                tpl["tool_calls_rendered"] == tpl["tool_calls_expected"]
                and tpl["tool_responses_rendered"] == tpl["tool_responses_expected"]
                and not tpl["tool_call_roundtrip_mismatches"]
                and tpl["rows_rendered"] == (len(train_rows) if split == "train" else len(val_rows))
            )
            checks.append({
                "name": f"template_roundtrip_{split}",
                "status": "pass" if roundtrip_ok else "fail",
                "detail": (
                    f"rows {tpl['rows_rendered']}, calls {tpl['tool_calls_rendered']}/{tpl['tool_calls_expected']}, "
                    f"responses {tpl['tool_responses_rendered']}/{tpl['tool_responses_expected']}, "
                    f"roundtrip mismatches {len(tpl['tool_call_roundtrip_mismatches'])}"
                ),
            })

        # Overlong handling.
        for split in ("train", "val"):
            lengths = report["lengths"][split]
            pct = lengths.get("over_max_pct", 0.0)
            count = lengths.get("over_max_rows", 0)
            if overlong_policy == "error" and count:
                errors.append({"split": split, "id": "<lengths>", "error": f"{count} row(s) exceed max_seq_length {max_seq_length}"})
                status = "fail"
            elif count and pct > 25.0:
                errors.append({"split": split, "id": "<lengths>", "error": f"{pct}% of rows exceed max_seq_length {max_seq_length}; raise max_seq_length or accept a large data cut"})
                status = "fail"
            elif count and pct > 5.0:
                warnings.append({"split": split, "id": "<lengths>", "warning": f"{pct}% of rows exceed max_seq_length {max_seq_length} and will be dropped"})
                status = "warn"
            else:
                status = "pass"
            checks.append({
                "name": f"length_budget_{split}",
                "status": status,
                "detail": f"max_seq_length={max_seq_length}; {count} overlong row(s), {pct}% of split",
            })

        # Reasoning / think sanity.
        for split in ("train", "val"):
            tpl = report["template"][split]
            if tpl["reasoning_turns"] != tpl["think_blocks_in_assistant_spans"]:
                warnings.append({
                    "split": split, "id": "<template>",
                    "warning": f"{tpl['reasoning_turns']} reasoning turns but {tpl['think_blocks_in_assistant_spans']} <think> blocks in assistant spans; check multi-user-turn rows",
                })
        checks.append({
            "name": "reasoning_think_blocks",
            "status": "pass" if all(
                report["template"][split]["reasoning_turns"] == report["template"][split]["think_blocks_in_assistant_spans"]
                for split in ("train", "val")
            ) else "warn",
            "detail": "reasoning_content turns and <think> blocks in assistant spans match" if all(
                report["template"][split]["reasoning_turns"] == report["template"][split]["think_blocks_in_assistant_spans"]
                for split in ("train", "val")
            ) else "count mismatch; see warnings",
        })

    # Split size warnings.
    total_rows = len(train_rows) + len(val_rows)
    if val_rows and len(val_rows) < 20:
        warnings.append({"split": "val", "id": "<split>", "warning": f"val has only {len(val_rows)} rows; eval will be noisy"})
    if train_rows and len(train_rows) < 50:
        warnings.append({"split": "train", "id": "<split>", "warning": f"train has only {len(train_rows)} rows; expect a small pilot signal only"})
    if total_rows and len(val_rows) / total_rows > 0.35:
        warnings.append({"split": "val", "id": "<split>", "warning": f"val is {len(val_rows)}/{total_rows} rows ({100 * len(val_rows) / total_rows:.1f}%); consider a smaller held-out split"})
    if total_rows:
        checks.append({
            "name": "split_sizes",
            "status": "pass" if len(val_rows) >= 20 and len(train_rows) >= 50 else "warn",
            "detail": f"train={len(train_rows)}, val={len(val_rows)}",
        })

    # PII warning (review only).
    if not args.no_tokenize:
        pii = report.get("pii", {})
        pii_rows = sum(
            pii.get(split, {}).get(key, 0)
            for split in ("train", "val")
            for key in ("rows_with_email", "rows_with_phone", "rows_with_ssn")
        )
        if pii_rows:
            warnings.append({"split": "both", "id": "<pii>", "warning": f"PII regex signals in {pii_rows} row-category count(s); review report.pii before training"})
        checks.append({
            "name": "pii_scan",
            "status": "warn" if pii_rows else "pass",
            "detail": f"{pii_rows} PII signal(s); regex only, manual review required" if pii_rows else "no email/phone/SSN regex signals",
        })

    # Error and warning caps for the report payload (full counts stay in summary).
    all_error_count = len(errors)
    all_warning_count = len(warnings)
    report["errors"] = cap_list(errors, 200)[0]
    report["warnings"] = cap_list(warnings, 200)[0]
    report["errors_truncated"] = all_error_count > 200
    report["warnings_truncated"] = all_warning_count > 200

    if args.fail_on_warnings and all_warning_count:
        all_error_count += all_warning_count
    status = "pass" if all_error_count == 0 else "fail"

    train_over = report["lengths"]["train"].get("over_max_rows", 0) if not args.no_tokenize else 0
    val_over = report["lengths"]["val"].get("over_max_rows", 0) if not args.no_tokenize else 0
    train_ready = max(0, len(train_rows) - train_over)
    val_ready = max(0, len(val_rows) - val_over)
    report["summary"] = {
        "status": status,
        "errors": all_error_count,
        "warnings": all_warning_count,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_over_max": train_over,
        "val_over_max": val_over,
        "train_ready_rows": train_ready,
        "val_ready_rows": val_ready,
        "max_seq_length": max_seq_length,
        "overlong_policy": overlong_policy,
        "truncated_to_max_rows": truncated,
    }

    # Optional ready files.
    if args.write_ready:
        ready_dir = Path(args.write_ready).resolve()
        ready_dir.mkdir(parents=True, exist_ok=True)
        bad_ids = {item["id"] for item in findings["row_errors"]}
        if tokenizer is not None and not args.no_tokenize:
            # Overlong rows are identified by encoding again, so the ready files match the trainer's filter exactly.
            overlong_by_split = {"train": set(), "val": set()}
            for split, rows in (("train", train_rows), ("val", val_rows)):
                for row in rows:
                    if not isinstance(row, dict) or row.get("id") in bad_ids:
                        continue
                    try:
                        if dc.encode_row(row, tokenizer, max_seq_length)["overlong"]:
                            overlong_by_split[split].add(row.get("id"))
                    except dc.DataContractError:
                        pass
        else:
            overlong_by_split = {"train": set(), "val": set()}
        manifest = {"created_at": created_at, "contract": dc.CONTRACT, "max_seq_length": max_seq_length,
                    "overlong_policy": overlong_policy, "splits": {}}
        for split, rows, path in (("train", train_rows, train_path), ("val", val_rows, val_path)):
            kept = []
            dropped_invalid = 0
            dropped_overlong = 0
            for row in rows:
                if not isinstance(row, dict) or row.get("id") in bad_ids or row.get("id") in overlong_by_split[split]:
                    if isinstance(row, dict) and row.get("id") in overlong_by_split[split]:
                        dropped_overlong += 1
                    else:
                        dropped_invalid += 1
                    continue
                kept.append(dc.to_canonical(row))
            target = ready_dir / f"{split}.jsonl"
            with target.open("w", encoding="utf-8", newline="\n") as handle:
                for row in kept:
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            manifest["splits"][split] = {
                "source": str(path), "source_sha256": report["data"][split]["sha256"],
                "rows_source": len(rows), "rows_ready": len(kept),
                "dropped_invalid": dropped_invalid, "dropped_overlong": dropped_overlong,
                "ready_path": str(target), "ready_sha256": dc.sha256_file(target),
            }
            print(f"ready {split}: {len(kept)} rows -> {target} (dropped invalid {dropped_invalid}, overlong {dropped_overlong})")
        write_json(ready_dir / "manifest.json", manifest)
        report["ready_dir"] = str(ready_dir)

    # Optional hash lock.
    if args.write_lock:
        if all_error_count and not args.force:
            print(f"refusing --write-lock: {all_error_count} error(s); fix them or pass --force")
        else:
            lock = {
                "schema_version": 1,
                "created_at": created_at,
                "contract": dc.CONTRACT,
                "max_seq_length": max_seq_length,
                "overlong_policy": overlong_policy,
                "train": {
                    "file": str(train_path),
                    "bytes": report["data"]["train"]["bytes"],
                    "sha256": report["data"]["train"]["sha256"],
                    "rows": len(train_rows),
                    "over_max_rows": train_over,
                },
                "val": {
                    "file": str(val_path),
                    "bytes": report["data"]["val"]["bytes"],
                    "sha256": report["data"]["val"]["sha256"],
                    "rows": len(val_rows),
                    "over_max_rows": val_over,
                },
                "tokenizer": {
                    "tokenizer_json_sha256": (report.get("tokenizer", {}).get("tokenizer.json") or {}).get("sha256"),
                    "chat_template_sha256": (report.get("tokenizer", {}).get("chat_template.jinja") or {}).get("sha256"),
                },
                "config_sha256": report["config"]["sha256"],
            }
            lock_path = Path(args.write_lock).resolve()
            write_json(lock_path, lock)
            report["lock_path"] = str(lock_path)
            print(f"wrote lock: {lock_path}")

    report_path = Path(args.report).resolve()
    write_json(report_path, report)
    print(f"wrote report: {report_path}")
    if not args.no_markdown:
        markdown_path = report_path.with_suffix(".md")
        markdown_path.write_text(build_markdown(report), encoding="utf-8")
        print(f"wrote summary: {markdown_path}")

    # Console summary.
    print("")
    print(f"contract: {dc.CONTRACT}")
    print(f"data: train {len(train_rows)} rows ({report['data']['train']['sha256'][:16]}...), val {len(val_rows)} rows ({report['data']['val']['sha256'][:16]}...)")
    if not args.no_tokenize:
        for split in ("train", "val"):
            lengths = report["lengths"][split]
            stats = lengths["tokens"]
            print(f"{split}: tokens p50={stats['p50']} p90={stats['p90']} p95={stats['p95']} p99={stats['p99']} max={stats['max']} "
                  f"over_max={lengths['over_max_rows']} ({lengths['over_max_pct']}%)")
            tpl = report["template"][split]
            print(f"{split}: rendered={tpl['rows_rendered']}, tool calls {tpl['tool_calls_rendered']}/{tpl['tool_calls_expected']}, "
                  f"tool responses {tpl['tool_responses_rendered']}/{tpl['tool_responses_expected']}, "
                  f"roundtrip_mismatches={len(tpl['tool_call_roundtrip_mismatches'])}")
        cov = report["coverage"]["train"]
        print(f"train categories: {cov['categories']}")
        print(f"train tool names: {cov['tool_call_names']}")
        print(f"train meta actions: {cov['meta_actions']}")
        print(f"train sources: {cov['sources']}")
    else:
        print("tokenization/length/template checks skipped (--no-tokenize)")
    print(f"errors: {all_error_count}, warnings: {all_warning_count}")
    for item in report["errors"][:10]:
        print(f"  ERROR {item.get('split', '?')}/{item.get('id', '?')}: {item.get('error')}")
    for item in report["warnings"][:10]:
        print(f"  WARN  {item.get('split', '?')}/{item.get('id', '?')}: {item.get('warning')}")
    print(f"status: {status.upper()}")
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
