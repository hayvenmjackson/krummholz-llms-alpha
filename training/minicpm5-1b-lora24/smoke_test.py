"""CPU smoke test for the MiniCPM5-1B LoRA r=24 SFT pipeline.

Runs locally, with no GPU and no network:
  1. config invariants (r=24, alpha=48, target modules, BF16, sequence length, LR, seed)
  2. schema and split checks on the synthetic fixtures in samples/
  3. real-tokenizer template rendering: tool calls, tool responses, <think>, assistant-only
     label mask, header masking, padding and collation
  4. a one-step tiny random-Llama LoRA training run through train_sft.py on CPU
     (same tokenizer, same LoRA config, same masking and loop, not MiniCPM5 weights)
  5. adapter reload with PEFT, and checks that the base model/tokenizer directory
     was not modified and no base weights were written to the run directory

This does NOT validate MiniCPM5-1B weight quality, GPU throughput or benchmark accuracy.
See README.md for the dry run on real data and the RunPod plan.

Usage (PowerShell, from the worktree root):
  python training/minicpm5-1b-lora24/smoke_test.py `
    --tokenizer-dir C:\\Users\\hayve\\Models\\MiniCPM5-1B\\hf `
    --report training/minicpm5-1b-lora24/reports/smoke-test.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_contract as dc  # noqa: E402
import train_sft  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU smoke test for the MiniCPM5-1B LoRA r=24 SFT pipeline.")
    parser.add_argument("--config", default=str(HERE / "config.json"))
    parser.add_argument("--tokenizer-dir", default=None,
                        help="Directory with the real MiniCPM5 tokenizer files. Default: .scratch/tokenizer-ref if present, else config model.local_dir.")
    parser.add_argument("--samples-dir", default=str(HERE / "samples"))
    parser.add_argument("--work-dir", default=str(HERE / ".scratch" / "smoke"))
    parser.add_argument("--report", default=str(HERE / "reports" / "smoke-test.json"))
    parser.add_argument("--skip-tiny-train", action="store_true", help="Run checks 1-3 only (no tiny training run).")
    parser.add_argument("--timeout", type=int, default=1200, help="Tiny training subprocess timeout in seconds.")
    return parser.parse_args(argv)


def hash_tree(directory: Path, names: list[str] | None = None) -> dict[str, str]:
    result: dict[str, str] = {}
    if names is None:
        files = sorted(path for path in directory.iterdir() if path.is_file())
    else:
        files = [directory / name for name in names if (directory / name).is_file()]
    for path in files:
        result[path.name] = dc.sha256_file(path)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    config_path = Path(args.config).resolve()
    config = train_sft.load_config(config_path)
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> bool:
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)[:600]})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
        return bool(ok)

    print(f"== MiniCPM5-1B LoRA r=24 smoke test at {datetime.now().astimezone().isoformat(timespec='seconds')} ==", flush=True)

    # 1. Config invariants.
    print("1. config invariants", flush=True)
    train_sft.validate_config(config)
    lora = config["lora"]
    train = config["train"]
    ok_config = (
        lora["r"] == 24
        and lora["lora_alpha"] == 48
        and set(lora["target_modules"]) == train_sft.REQUIRED_TARGET_MODULES
        and train["bf16"] is True
        and config["max_seq_length"] == 4096
        and 0 < float(train["learning_rate"]) <= 0.01
        and int(train["num_train_epochs"]) >= 1
        and int(train["per_device_train_batch_size"]) >= 1
        and int(train["gradient_accumulation_steps"]) >= 1
    )
    check("config_invariants", ok_config, f"r={lora['r']} alpha={lora['lora_alpha']} targets={len(lora['target_modules'])} bf16={train['bf16']} max_seq={config['max_seq_length']}")
    check("lora_alpha_is_2x_rank", lora["lora_alpha"] == 2 * lora["r"], f"alpha/r={lora['lora_alpha'] / lora['r']}")
    check("dropout_set", 0 < float(lora["lora_dropout"]) < 1, f"dropout={lora['lora_dropout']}")
    check("seed_set", isinstance(train.get("seed"), int), f"seed={train.get('seed')}")

    # Tokenizer directory resolution.
    if args.tokenizer_dir:
        tokenizer_dir = Path(args.tokenizer_dir).resolve()
    elif (HERE / ".scratch" / "tokenizer-ref" / "tokenizer.json").exists():
        tokenizer_dir = (HERE / ".scratch" / "tokenizer-ref").resolve()
    else:
        tokenizer_dir = Path(config["model"]["local_dir"]).resolve()
    print(f"   tokenizer dir: {tokenizer_dir}", flush=True)
    tokenizer_files = ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                       "generation_config.json", "special_tokens_map.json"]
    before_hashes = hash_tree(tokenizer_dir, tokenizer_files)
    tokenizer, tokenizer_info = train_sft.load_tokenizer(tokenizer_dir, config)
    check("real_tokenizer_loaded", tokenizer_info["ids"]["im_start_id"] == 130072 and tokenizer_info["ids"]["im_end_id"] == 130073,
          f"pad={tokenizer_info['pad_token']!r} im_end={tokenizer_info['ids']['im_end_id']} template={tokenizer_info['chat_template_sha256'][:16]}...")

    # 2. Schema on the synthetic fixtures.
    print("2. schema on synthetic fixtures", flush=True)
    samples_dir = Path(args.samples_dir).resolve()
    train_rows, train_errors = dc.read_jsonl(samples_dir / "train.jsonl")
    val_rows, val_errors = dc.read_jsonl(samples_dir / "val.jsonl")
    findings = dc.validate_dataset(train_rows, val_rows)
    check("samples_parse", not train_errors and not val_errors, f"train={len(train_rows)} val={len(val_rows)} parse_errors={len(train_errors) + len(val_errors)}")
    check("samples_schema", findings["errors"] == 0, f"errors={findings['errors']} warnings={findings['warnings']}")
    check("samples_roles_and_tools", findings["coverage"]["train"]["rows_with_tool_calls"] == 4 and findings["coverage"]["val"]["rows_with_tool_calls"] == 2,
          f"train tools={findings['coverage']['train']['tool_call_names']}")
    check("samples_split_no_leakage", not any(findings["leakage"].values()), f"leakage={findings['leakage']}")

    # 3. Template, label mask, padding and collation with the real tokenizer.
    print("3. template rendering, assistant-only labels, padding", flush=True)
    max_seq = int(config["max_seq_length"])
    pad_id = int(config["tokenizer"]["pad_token_id"])
    pad_multiple = int(config["tokenizer"].get("pad_to_multiple_of", 8))
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    tool_response_id = tokenizer.convert_tokens_to_ids("<tool_response>")
    encoder_checks = {"rows": 0, "supervised_tokens": 0, "tool_calls": 0, "tool_responses": 0, "think_blocks": 0}
    template_ok = True
    errors: list[str] = []
    encoded_train: list[dict] = []
    for split, rows in (("train", train_rows), ("val", val_rows)):
        for row in rows:
            row_id = row.get("id")
            expected_turns = sum(1 for m in row["messages"] if m["role"] == "assistant")
            expected_calls = sum(len(m.get("tool_calls") or []) for m in row["messages"] if m["role"] == "assistant")
            expected_tool_messages = sum(1 for m in row["messages"] if m["role"] == "tool")
            encoded = dc.encode_row(row, tokenizer, max_seq, keep_text=True)
            text = encoded["text"]
            ids = encoded["input_ids"]
            labels = encoded["labels"]
            if split == "train":
                encoded_train.append(encoded)
            encoder_checks["rows"] += 1
            encoder_checks["supervised_tokens"] += encoded["n_supervised"]
            encoder_checks["tool_calls"] += expected_calls
            encoder_checks["tool_responses"] += expected_tool_messages

            # Assistant spans and independent span-mask comparison.
            spans = dc.assistant_spans(text)
            if len(spans) != expected_turns:
                errors.append(f"{row_id}: {len(spans)} spans vs {expected_turns} assistant turns")
            # Supervised text must contain exactly the assistant content, never the tool definitions or tool responses.
            supervised_ids = [token for token, label in zip(ids, labels) if label != -100]
            supervised_text = tokenizer.decode(supervised_ids, skip_special_tokens=False)
            if "# Tools" in supervised_text or "Tool usage guidelines" in supervised_text:
                errors.append(f"{row_id}: system prompt/tool definitions leaked into supervised tokens")
            if "<tool_response>" in supervised_text or "</tool_response>" in supervised_text:
                errors.append(f"{row_id}: tool response leaked into supervised tokens")
            if supervised_text.count("<function name=\"") != expected_calls:
                errors.append(f"{row_id}: supervised XML calls {supervised_text.count('<function name=')} vs expected {expected_calls}")
            if supervised_text.count("<|im_end|>") != expected_turns:
                errors.append(f"{row_id}: supervised <|im_end|> count {supervised_text.count('<|im_end|>')} vs {expected_turns} assistant turns")
            encoder_checks["think_blocks"] += supervised_text.count("<think>")
            # Every supervised token must lie inside a span, and every span token must be supervised.
            offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            mask_from_spans = []
            for (tok_start, tok_end) in offsets:
                inside = any(tok_start >= start and tok_end <= end and tok_end > tok_start for start, end in spans)
                mask_from_spans.append(inside)
            label_mask = [label != -100 for label in labels]
            if mask_from_spans != label_mask:
                errors.append(f"{row_id}: label mask differs from the independently computed span mask")

            # Header tokens are prompt tokens and must be masked. Only the <|im_end|> that closes an
            # assistant span is supervised; system, user and tool turns close with a masked <|im_end|>.
            for index, token in enumerate(ids):
                if token == im_start:
                    if labels[index] != -100:
                        errors.append(f"{row_id}: im_start at {index} is supervised")
                    if index + 1 < len(ids) and tokenizer.decode([ids[index + 1]]).strip() == "assistant" and labels[index + 1] != -100:
                        errors.append(f"{row_id}: assistant header token at {index + 1} is supervised")
                    if index + 2 < len(ids) and ids[index + 2] in (220, 198, 271) and labels[index + 2] != -100:
                        errors.append(f"{row_id}: header newline at {index + 2} is supervised")
                if token == im_end:
                    if mask_from_spans[index] and labels[index] != token:
                        errors.append(f"{row_id}: assistant closing im_end at {index} is not supervised")
                    if not mask_from_spans[index] and labels[index] != -100:
                        errors.append(f"{row_id}: non-assistant im_end at {index} is supervised")
                if token == tool_response_id and labels[index] != -100:
                    errors.append(f"{row_id}: tool_response token at {index} is supervised")
            if labels[0] != -100:
                errors.append(f"{row_id}: BOS is supervised")
            if not any(label != -100 for label in labels):
                errors.append(f"{row_id}: no supervised tokens")
            if encoded["overlong"]:
                errors.append(f"{row_id}: sample exceeds max_seq_length={max_seq}")

    template_ok = not errors
    for error in errors:
        print(f"    ERROR {error}", flush=True)
    check("template_assistant_only_mask", template_ok, f"rows={encoder_checks['rows']} supervised_tokens={encoder_checks['supervised_tokens']} tool_calls={encoder_checks['tool_calls']} think_blocks={encoder_checks['think_blocks']} errors={len(errors)}")
    check("assistant_header_masked", template_ok, "im_start, 'assistant' and header newline are -100; content through im_end is supervised")
    check("tool_responses_masked", template_ok, f"tool_response tokens={encoder_checks['tool_responses']} are -100; no tool definitions in supervised text")
    check("tool_calls_rendered_once", template_ok, f"supervised <function name=...> count matches {encoder_checks['tool_calls']} tool calls; default template rendering (no has_tool_sep)")

    # Collation and padding.
    import torch

    batch = train_sft.collate_rows(encoded_train[:2], pad_id, pad_multiple, max_seq)
    max_len = max(len(item["input_ids"]) for item in encoded_train[:2])
    target = batch["input_ids"].shape[1]
    pad_mask = batch["attention_mask"] == 0
    collate_ok = (
        batch["input_ids"].shape[0] == 2
        and target >= max_len
        and target % pad_multiple == 0
        and target <= max_seq
        and bool((batch["labels"][pad_mask] == -100).all().item())
        and bool((batch["input_ids"][pad_mask] == pad_id).all().item())
        and bool((batch["attention_mask"][~pad_mask] == 1).all().item())
    )
    check("collate_padding", collate_ok, f"shape={tuple(batch['input_ids'].shape)} max_len={max_len} pad_multiple={pad_multiple} pad_labels_all_-100={bool((batch['labels'][pad_mask] == -100).all().item()) if pad_mask.any() else 'no padding needed'}")

    # 4. Tiny random-model training run through the real CLI and loop.
    tiny_info: dict = {}
    run_dir = Path(args.work_dir).resolve() / "run"
    smoke_dir = run_dir.parent
    if not args.skip_tiny_train:
        print("4. tiny random-model training run (CPU, through train_sft.py)", flush=True)
        smoke_dir.mkdir(parents=True, exist_ok=True)
        if run_dir.exists():
            shutil.rmtree(run_dir)
        lock_path = smoke_dir / "data.lock.json"
        lock = {
            "schema_version": 1,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "contract": dc.CONTRACT,
            "max_seq_length": max_seq,
            "overlong_policy": config["overlong_policy"],
            "train": {"file": str(samples_dir / "train.jsonl"), "bytes": (samples_dir / "train.jsonl").stat().st_size,
                      "sha256": dc.sha256_file(samples_dir / "train.jsonl"), "rows": len(train_rows)},
            "val": {"file": str(samples_dir / "val.jsonl"), "bytes": (samples_dir / "val.jsonl").stat().st_size,
                    "sha256": dc.sha256_file(samples_dir / "val.jsonl"), "rows": len(val_rows)},
        }
        train_sft.atomic_json(lock_path, lock)
        smoke_config = json.loads(json.dumps(config))
        smoke_config["experiment"] = "minicpm5-1b-agentic-lora24-smoke"
        smoke_config["model"]["local_dir"] = str(tokenizer_dir)
        smoke_config["data"]["dir"] = str(samples_dir)
        smoke_config["data"]["lock_path"] = str(lock_path)
        smoke_config["train"].update({
            "num_train_epochs": 1,
            "eval_steps": 0,
            "save_steps": 0,
            "save_total_limit": 1,
            "logging_steps": 1,
            "generate_eval_samples": 1,
            "generate_max_new_tokens": 6,
            "eval_at_start": True,
        })
        smoke_config["output"]["dir"] = str(run_dir)
        smoke_config_path = smoke_dir / "config.smoke.json"
        smoke_config_path.write_text(json.dumps(smoke_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        command = [
            sys.executable, str(HERE / "train_sft.py"),
            "--config", str(smoke_config_path),
            "--model", str(tokenizer_dir),
            "--data-dir", str(samples_dir),
            "--output-dir", str(run_dir),
            "--tiny-model",
            "--max-steps", "1",
        ]
        environment = dict(os.environ)
        environment["PYTHONIOENCODING"] = "utf-8"
        environment["PYTHONUTF8"] = "1"
        console_path = smoke_dir / "train_console.log"
        print("   running: " + " ".join(command[1:]), flush=True)
        proc = subprocess.run(command, cwd=str(HERE), env=environment, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=args.timeout)
        console = (proc.stdout or "") + ("\n--- stderr ---\n" + proc.stderr if proc.stderr else "")
        console_path.write_text(console, encoding="utf-8")
        tail = "\n".join(console.strip().splitlines()[-8:])
        print("   console tail:\n" + "\n".join("     " + line for line in tail.splitlines()), flush=True)
        check("tiny_train_exit_zero", proc.returncode == 0, f"exit={proc.returncode}; console={console_path}")

        manifest_path = run_dir / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        tiny_info = {
            "exit_code": proc.returncode,
            "command": command,
            "console": str(console_path),
            "manifest": str(manifest_path),
            "status": manifest.get("status"),
            "steps": (manifest.get("training") or {}).get("completed_steps"),
            "trainable_params": (manifest.get("lora") or {}).get("trainable_params"),
            "trainable_pct_of_base": (manifest.get("lora") or {}).get("trainable_pct_of_base"),
            "base_val": (manifest.get("metrics") or {}).get("base_val"),
            "final_val": (manifest.get("metrics") or {}).get("final"),
            "generation_eval": (manifest.get("metrics") or {}).get("generation_eval"),
            "lock": (manifest.get("data") or {}).get("lock", {}).get("status"),
        }
        check("tiny_train_completed", manifest.get("status") == "completed" and tiny_info["steps"] == 1,
              f"status={manifest.get('status')} steps={tiny_info['steps']}")
        check("tiny_train_val_metrics_finite", bool(tiny_info["final_val"]) and tiny_info["final_val"].get("loss") is not None and tiny_info["final_val"].get("loss") == tiny_info["final_val"].get("loss"),
              f"base_loss={None if not tiny_info['base_val'] else tiny_info['base_val'].get('loss')} final_loss={None if not tiny_info['final_val'] else tiny_info['final_val'].get('loss')}")
        check("tiny_train_lock_verified", tiny_info["lock"] == "verified", f"lock={tiny_info['lock']}")
        gen = tiny_info["generation_eval"] or {}
        check("tiny_generation_eval_ran", gen.get("samples") == 1 and not gen.get("error") and gen.get("generation_errors") == 0,
              f"samples={gen.get('samples')} errors={gen.get('generation_errors')} exact={gen.get('overall_exact')} (random tiny model; value is not a quality signal)")
        adapter_cfg_path = run_dir / "adapter_final" / "adapter_config.json"
        adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8")) if adapter_cfg_path.exists() else {}
        check("adapter_config_r24_alpha48", adapter_cfg.get("r") == 24 and adapter_cfg.get("lora_alpha") == 48 and set(adapter_cfg.get("target_modules", [])) == train_sft.REQUIRED_TARGET_MODULES,
              f"r={adapter_cfg.get('r')} alpha={adapter_cfg.get('lora_alpha')} targets={adapter_cfg.get('target_modules')}")
        adapter_files = sorted(path.name for path in (run_dir / "adapter_final").iterdir()) if (run_dir / "adapter_final").exists() else []
        check("adapter_saved_without_base_weights", "adapter_model.safetensors" in adapter_files and "adapter_config.json" in adapter_files and not any(name.startswith("model-") for name in adapter_files),
              f"adapter_final files={adapter_files}")
        base_weights_in_run = [str(path) for path in run_dir.rglob("model-*.safetensors")]
        check("run_dir_has_no_base_model", not base_weights_in_run, f"base weights in run dir: {base_weights_in_run}")
        # Adapter reload into a freshly seeded tiny base.
        try:
            from peft import PeftModel

            train_sft.set_seed(int(config["train"].get("seed", 42)))
            base, _ = train_sft.build_tiny_base(config, tokenizer)
            reloaded = PeftModel.from_pretrained(base, str(run_dir / "adapter_final"), is_trainable=False)
            reloaded.eval()
            short = encoded_train[0]["input_ids"][:64]
            input_ids = torch.tensor([short], dtype=torch.long)
            with torch.no_grad():
                logits = reloaded(input_ids=input_ids, use_cache=False).logits
            reload_ok = bool(torch.isfinite(logits).all().item())
            reload_detail = f"logits shape={tuple(logits.shape)} finite={reload_ok}"
        except Exception as exc:  # noqa: BLE001
            reload_ok = False
            reload_detail = f"{type(exc).__name__}: {exc}"
        check("adapter_reloads_with_peft", reload_ok, reload_detail)

    # 5. Base model/tokenizer directory unchanged, no base pollution.
    print("5. base model pollution checks", flush=True)
    after_hashes = hash_tree(tokenizer_dir, tokenizer_files)
    check("tokenizer_dir_unchanged", before_hashes == after_hashes, f"{len(before_hashes)} files hashed before and after")
    model_dir = Path(config["model"]["local_dir"]).resolve()
    output_dir = Path(config["output"]["dir"]).resolve()
    check("output_not_model_dir", output_dir != model_dir, f"output={output_dir} model={model_dir}")

    # Summary.
    passed = sum(1 for item in checks if item["ok"])
    failed = [item for item in checks if not item["ok"]]
    elapsed = round(time.perf_counter() - started, 1)
    report = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "kind": "cpu-smoke-test",
        "tokenizer_dir": str(tokenizer_dir),
        "samples_dir": str(samples_dir),
        "workspace": str(smoke_dir),
        "tiny_training": tiny_info,
        "checks": checks,
        "summary": {"passed": passed, "failed": len(failed), "total": len(checks), "status": "pass" if not failed else "fail", "seconds": elapsed},
        "scope": "Config, schema, template, assistant-only masking, padding, tiny random-Llama LoRA loop, adapter save/reload. Not MiniCPM5-1B weights, GPU training or benchmark quality.",
    }
    report_path = Path(args.report).resolve()
    train_sft.atomic_json(report_path, report)
    print("", flush=True)
    print(f"smoke test: {passed}/{len(checks)} checks passed, {len(failed)} failed in {elapsed} s", flush=True)
    print(f"report: {report_path}", flush=True)
    if failed:
        for item in failed:
            print(f"  FAILED {item['name']}: {item['detail']}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
