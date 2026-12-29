"""MiniCPM5-1B LoRA rank 24 SFT trainer for the agentic computer-use data.

A clean custom loop built on Transformers + PEFT:
  - loads the pinned MiniCPM5-1B BF16 weights from a local directory (no network)
  - attaches LoRA r=24, alpha=48 on q/k/v/o/gate/up/down projections
  - formats each row with the official MiniCPM5 chat template, including tools and
    tool responses, and supervises only assistant content through the closing
    <|im_end|> token (prompt, tool responses and role headers are masked)
  - right-pads batches with the tokenizer pad token and -100 labels
  - trains with AdamW + cosine schedule + warmup in BF16 with gradient checkpointing
  - evaluates val loss, perplexity and supervised-token accuracy at a fixed cadence
  - runs a small greedy next-action generation check on val rows
  - saves only the adapter (never the base model) and writes a full run manifest
    with config, data hashes, model hashes, environment and metrics

Usage (PowerShell, dry run locally):
  python training/minicpm5-1b-lora24/train_sft.py --dry-run `
    --data-dir C:\\Users\\hayve\\DATASETS\\agentic-computer-use `
    --model C:\\Users\\hayve\\Models\\MiniCPM5-1B\\hf

Usage on a GPU pod: see runpod_runbook.md. This script never stops or terminates
the pod; stopping billing is a separate operator action.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_contract as dc  # noqa: E402

# Transformers 5.27 enables Hub kernelization by default. At model.train() it calls the
# Hugging Face kernel registry, which made an anonymous training run fail with a 429 on
# kernels-community/activation. This trainer is a local BF16 LoRA loop; keep it offline.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

DEFAULT_CONFIG = HERE / "config.json"
REPO_ROOT = HERE.parents[1]
EXPERIMENT_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
REQUIRED_TARGET_MODULES = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}
CONTROL_TOKEN_RE = re.compile(r"<\|im_(?:start|end)\|>|<s>|</s>|<unk>|<\|im_sep\|>")


class ConfigError(Exception):
    """Raised when the config or inputs fail preflight."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def local_now() -> tuple[str, str]:
    now = datetime.now().astimezone()
    return now.isoformat(timespec="seconds"), now.astimezone().strftime("%Y-%m-%d %H:%M %Z")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: Path, item: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


class RunLogger:
    def __init__(self, output_dir: Path | None = None):
        self.path = (output_dir / "train.log") if output_dir else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str) -> None:
        stamp = datetime.now().astimezone().strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        print(line, flush=True)
        if self.path:
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


def git_info() -> dict:
    info: dict[str, Any] = {"repo_root": str(REPO_ROOT), "commit": None, "branch": None, "dirty": None}
    for key, args in (
        ("commit", ["rev-parse", "HEAD"]),
        ("branch", ["rev-parse", "--abbrev-ref", "HEAD"]),
    ):
        try:
            result = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=10, check=False)
            info[key] = result.stdout.strip() or None
        except Exception:  # noqa: BLE001
            info[key] = None
    try:
        result = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True, text=True, timeout=10, check=False)
        info["dirty"] = bool(result.stdout.strip()) if result.returncode == 0 else None
    except Exception:  # noqa: BLE001
        info["dirty"] = None
    return info


def environment_info(*, include_torch: bool = False) -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {
            name: package_version(name)
            for name in (
                "torch",
                "transformers",
                "tokenizers",
                "peft",
                "accelerate",
                "datasets",
                "safetensors",
                "huggingface_hub",
                "numpy",
                "PyYAML",
            )
        },
    }
    if include_torch:
        import torch

        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            properties = torch.cuda.get_device_properties(device)
            info["gpu"] = {
                "name": properties.name,
                "vram_bytes": properties.total_memory,
                "vram_gb": round(properties.total_memory / 1e9, 2),
                "compute_capability": f"{properties.major}.{properties.minor}",
                "device_count": torch.cuda.device_count(),
            }
        info["cuda_bf16_supported"] = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    return info


# ---------------------------------------------------------------------------
# Config and path handling
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MiniCPM5-1B LoRA r=24 SFT trainer (Transformers + PEFT).")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Experiment config JSON.")
    parser.add_argument("--model", default=None, help="Local model directory (default: config model.local_dir).")
    parser.add_argument("--data-dir", default=None, help="Directory with train.jsonl and val.jsonl (default: config data.dir).")
    parser.add_argument("--train-file", default=None, help="Train filename or path (default: config data.train).")
    parser.add_argument("--val-file", default=None, help="Val filename or path (default: config data.val).")
    parser.add_argument("--output-dir", default=None, help="Run output directory (default: config output.dir).")
    parser.add_argument("--max-steps", type=int, default=0, help="Stop after this many optimizer steps (0 = full run).")
    parser.add_argument("--dry-run", action="store_true", help="Validate config, model files, data, tokenizer and lengths; do not train.")
    parser.add_argument("--skip-weight-check", action="store_true", help="Skip the weight-file hash in dry-run or tiny-model mode only.")
    parser.add_argument("--ignore-lock", action="store_true", help="Do not enforce data.lock.json (records the override).")
    parser.add_argument("--skip-generate-eval", action="store_true", help="Skip the greedy next-action generation check.")
    parser.add_argument("--tiny-model", action="store_true", help="Smoke mode: CPU, random tiny LlamaForCausalLM with the real tokenizer; not the real model.")
    return parser.parse_args(argv)


def load_config(path: Path) -> dict:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ConfigError("config must be a JSON object")
    return config


def validate_config(config: dict) -> list[dict]:
    """Check the invariants this experiment depends on. Raises ConfigError on failure."""
    checks: list[dict] = []

    def check(name: str, condition: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(condition), "detail": detail})

    for key in ("experiment", "max_seq_length", "overlong_policy", "model", "tokenizer", "data", "lora", "train", "output"):
        check(f"top_level.{key}", key in config, f"present: {key in config}")
    if any(not item["ok"] for item in checks):
        raise ConfigError("config is missing required top-level keys: " + ", ".join(item["name"] for item in checks if not item["ok"]))

    experiment = config["experiment"]
    check("experiment.slug", isinstance(experiment, str) and bool(EXPERIMENT_RE.match(experiment)), f"experiment={experiment!r}")
    max_seq = config["max_seq_length"]
    check("max_seq_length", isinstance(max_seq, int) and not isinstance(max_seq, bool) and max_seq >= 128, f"max_seq_length={max_seq!r}")
    check("overlong_policy", config["overlong_policy"] in ("drop", "error"), f"overlong_policy={config['overlong_policy']!r}")

    model = config["model"]
    revision = model.get("revision")
    check("model.revision", isinstance(revision, str) and bool(re.fullmatch(r"[0-9a-f]{40}", revision)), f"revision={revision!r}")
    check("model.repo_id", isinstance(model.get("repo_id"), str) and bool(model["repo_id"]), f"repo_id={model.get('repo_id')!r}")
    check("model.torch_dtype", model.get("torch_dtype") in ("bfloat16", "bf16"), f"torch_dtype={model.get('torch_dtype')!r}")
    expected = model.get("expected_sha256") or {}
    for name in ("config.json", "chat_template.jinja", "tokenizer.json", model.get("weight_file", "")):
        check(f"model.expected_sha256.{name}", name in expected and bool(re.fullmatch(r"[0-9a-f]{64}", str(expected.get(name, "")))), f"{name} hash pinned")
    check("model.weight_file", bool(model.get("weight_file")), f"weight_file={model.get('weight_file')!r}")

    tokenizer = config["tokenizer"]
    check("tokenizer.pad_token", tokenizer.get("pad_token") == "</s>", f"pad_token={tokenizer.get('pad_token')!r}")
    check("tokenizer.eos_token", tokenizer.get("eos_token") == "</s>", f"eos_token={tokenizer.get('eos_token')!r}")
    check("tokenizer.pad_to_multiple_of", isinstance(tokenizer.get("pad_to_multiple_of", 8), int) and tokenizer.get("pad_to_multiple_of", 8) >= 1, f"pad_to_multiple_of={tokenizer.get('pad_to_multiple_of', 8)!r}")

    lora = config["lora"]
    check("lora.r", lora.get("r") == 24, f"r={lora.get('r')!r} (required 24)")
    check("lora.lora_alpha", lora.get("lora_alpha") == 48, f"lora_alpha={lora.get('lora_alpha')!r} (required 48)")
    dropout = lora.get("lora_dropout")
    check("lora.lora_dropout", isinstance(dropout, (int, float)) and 0 <= float(dropout) < 1, f"lora_dropout={dropout!r}")
    targets = lora.get("target_modules") or []
    check("lora.target_modules", REQUIRED_TARGET_MODULES.issubset(set(targets)) and len(targets) == len(set(targets)), f"target_modules={targets}")
    check("lora.bias", lora.get("bias") == "none", f"bias={lora.get('bias')!r}")
    check("lora.task_type", lora.get("task_type") == "CAUSAL_LM", f"task_type={lora.get('task_type')!r}")
    check("lora.use_dora", lora.get("use_dora") is False, f"use_dora={lora.get('use_dora')!r}")
    check("lora.use_rslora", lora.get("use_rslora") is False, f"use_rslora={lora.get('use_rslora')!r}")

    train = config["train"]
    epochs = train.get("num_train_epochs")
    check("train.num_train_epochs", isinstance(epochs, int) and not isinstance(epochs, bool) and epochs >= 1, f"num_train_epochs={epochs!r}")
    bs = train.get("per_device_train_batch_size")
    check("train.per_device_train_batch_size", isinstance(bs, int) and not isinstance(bs, bool) and bs >= 1, f"batch_size={bs!r}")
    accum = train.get("gradient_accumulation_steps")
    check("train.gradient_accumulation_steps", isinstance(accum, int) and not isinstance(accum, bool) and accum >= 1, f"grad_accum={accum!r}")
    lr = train.get("learning_rate")
    check("train.learning_rate", isinstance(lr, (int, float)) and 0 < float(lr) <= 0.01, f"learning_rate={lr!r}")
    check("train.bf16", train.get("bf16") is True, f"bf16={train.get('bf16')!r} (required for the primary run)")
    check("train.lr_scheduler_type", train.get("lr_scheduler_type") in ("cosine", "linear", "constant"), f"scheduler={train.get('lr_scheduler_type')!r}")
    warmup = train.get("warmup_ratio", 0)
    check("train.warmup_ratio", isinstance(warmup, (int, float)) and 0 <= float(warmup) < 1, f"warmup_ratio={warmup!r}")
    check("train.seed", isinstance(train.get("seed"), int), f"seed={train.get('seed')!r}")
    check("train.max_grad_norm", isinstance(train.get("max_grad_norm"), (int, float)) and float(train["max_grad_norm"]) > 0, f"max_grad_norm={train.get('max_grad_norm')!r}")
    for name in ("eval_steps", "save_steps", "save_total_limit", "logging_steps", "eval_batch_size"):
        value = train.get(name)
        check(f"train.{name}", isinstance(value, int) and not isinstance(value, bool) and value >= 0, f"{name}={value!r}")
    check("train.logging_steps", isinstance(train.get("logging_steps"), int) and train["logging_steps"] >= 1, f"logging_steps={train.get('logging_steps')!r}")
    check("train.eval_batch_size", isinstance(train.get("eval_batch_size"), int) and train["eval_batch_size"] >= 1, f"eval_batch_size={train.get('eval_batch_size')!r}")
    check("train.optimizer", train.get("optimizer", "adamw_torch") == "adamw_torch", f"optimizer={train.get('optimizer', 'adamw_torch')!r}")
    gen_samples = train.get("generate_eval_samples", 0)
    check("train.generate_eval_samples", isinstance(gen_samples, int) and gen_samples >= 0, f"generate_eval_samples={gen_samples!r}")

    data = config["data"]
    for name in ("dir", "train", "val", "lock_path"):
        check(f"data.{name}", isinstance(data.get(name), str) and bool(data.get(name)), f"{name}={data.get(name)!r}")

    failures = [item for item in checks if not item["ok"]]
    if failures:
        raise ConfigError("config invariant failure: " + "; ".join(f"{item['name']} ({item['detail']})" for item in failures))
    return checks


def resolve_runtime(args: argparse.Namespace, config: dict, config_path: Path) -> dict:
    base = config_path.parent

    def absolute(value: str | Path, anchor: Path = base) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else (anchor / path).resolve()

    model_dir = absolute(args.model or config["model"]["local_dir"])
    data_dir = absolute(args.data_dir or config["data"]["dir"])
    train_file = args.train_file or config["data"]["train"]
    val_file = args.val_file or config["data"]["val"]
    train_path = Path(train_file) if Path(train_file).is_absolute() else (data_dir / train_file)
    val_path = Path(val_file) if Path(val_file).is_absolute() else (data_dir / val_file)
    output_dir = absolute(args.output_dir or config["output"]["dir"])
    lock_path = absolute(config["data"]["lock_path"])
    tokenizer_dir = model_dir
    return {
        "config_path": config_path,
        "config_dir": base,
        "model_dir": model_dir.resolve(),
        "tokenizer_dir": tokenizer_dir.resolve(),
        "data_dir": data_dir.resolve(),
        "train_path": train_path.resolve(),
        "val_path": val_path.resolve(),
        "output_dir": output_dir.resolve(),
        "lock_path": lock_path.resolve(),
    }


def assert_output_safe(output_dir: Path, model_dir: Path) -> None:
    """Refuse output paths that could overwrite model files or land inside the data tree."""
    model_dir = model_dir.resolve()
    output_dir = output_dir.resolve()
    if output_dir == model_dir or model_dir in output_dir.parents or output_dir in model_dir.parents:
        raise ConfigError(f"output_dir {output_dir} overlaps the model directory {model_dir}; choose a separate run directory")
    if (output_dir / "model-00000-of-00001.safetensors").exists():
        raise ConfigError(f"output_dir {output_dir} looks like a model directory; refusing to write there")


# ---------------------------------------------------------------------------
# Model verification and tokenizer
# ---------------------------------------------------------------------------


def verify_model_files(model_dir: Path, config: dict, *, check_weights: bool, require_weights: bool) -> dict:
    info: dict[str, Any] = {"dir": str(model_dir), "files": {}, "weights_checked": False, "ok": True, "errors": []}
    model_cfg = config["model"]
    expected_hashes = model_cfg.get("expected_sha256") or {}
    expected_bytes = model_cfg.get("expected_bytes") or {}
    weight_file = model_cfg.get("weight_file")
    for name, expected in expected_hashes.items():
        path = model_dir / name
        entry: dict[str, Any] = {"expected_sha256": expected, "expected_bytes": expected_bytes.get(name)}
        is_weight = name == weight_file
        if not path.exists():
            entry["exists"] = False
            if is_weight and not check_weights:
                entry["skipped"] = "missing (weight check skipped for this mode)"
            elif is_weight and not require_weights:
                entry["skipped"] = "missing (allowed for this mode)"
            else:
                info["errors"].append(f"required model file missing: {path}")
            info["files"][name] = entry
            continue
        entry["exists"] = True
        entry["bytes"] = path.stat().st_size
        if is_weight and not check_weights:
            entry["skipped"] = "weight hash not checked (--skip-weight-check)"
            info["files"][name] = entry
            continue
        if is_weight and expected_bytes.get(name) is not None and entry["bytes"] != expected_bytes[name]:
            info["errors"].append(f"model weight size mismatch: {path} is {entry['bytes']} bytes, expected {expected_bytes[name]}")
        entry["sha256"] = dc.sha256_file(path)
        entry["match"] = entry["sha256"] == expected
        if is_weight:
            info["weights_checked"] = True
        if not entry["match"]:
            info["errors"].append(f"model file hash mismatch: {name} is {entry['sha256']}, expected {expected}")
        info["files"][name] = entry
    info["ok"] = not info["errors"]
    return info


def load_tokenizer(model_dir: Path, config: dict):
    from transformers import AutoTokenizer

    tok_cfg = config["tokenizer"]
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False, use_fast=bool(tok_cfg.get("use_fast", True))
        )
    except Exception as exc:  # noqa: BLE001
        raise ConfigError(f"cannot load tokenizer from {model_dir}: {exc}") from exc
    tokenizer.padding_side = str(tok_cfg.get("padding_side", "right"))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    required = {
        "bos_token": tok_cfg.get("bos_token"),
        "eos_token": tok_cfg.get("eos_token"),
        "pad_token": tok_cfg.get("pad_token"),
    }
    for name, expected in required.items():
        actual = getattr(tokenizer, name, None)
        if actual != expected:
            raise ConfigError(f"tokenizer.{name} is {actual!r}, expected {expected!r}; base revision may differ")
    ids = {
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "im_start_id": tokenizer.convert_tokens_to_ids("<|im_start|>"),
        "im_end_id": tokenizer.convert_tokens_to_ids("<|im_end|>"),
    }
    expected_ids = {
        "bos_token_id": tok_cfg.get("bos_token_id", 0),
        "pad_token_id": tok_cfg.get("pad_token_id", 1),
        "im_start_id": 130072,
        "im_end_id": 130073,
    }
    for name, expected in expected_ids.items():
        if ids.get(name) != expected:
            raise ConfigError(f"tokenizer {name} is {ids.get(name)!r}, expected {expected!r}")
    eos_expected = list(tok_cfg.get("eos_token_id", [1, 130073]))
    eos_actual = tokenizer.eos_token_id if isinstance(tokenizer.eos_token_id, list) else [tokenizer.eos_token_id]
    if not set(eos_actual).issubset(set(eos_expected)):
        raise ConfigError(f"tokenizer eos_token_id is {eos_actual}, expected one of {eos_expected}")
    eos_for_generation = sorted(set(eos_expected) | set(eos_actual))
    template = tokenizer.chat_template or ""
    if not template:
        raise ConfigError("tokenizer has no chat template; the official MiniCPM5 template is required")
    template_hash = dc.sha256_text(template)
    template_file = model_dir / str(tok_cfg.get("chat_template_file", "chat_template.jinja"))
    if template_file.exists():
        file_hash = dc.sha256_file(template_file)
        if template_hash != file_hash:
            raise ConfigError(f"tokenizer.chat_template hash {template_hash} differs from {template_file.name} hash {file_hash}")
    expected_template = (config["model"].get("expected_sha256") or {}).get("chat_template.jinja")
    if expected_template and template_hash != expected_template:
        raise ConfigError(f"chat template hash {template_hash} differs from pinned {expected_template}")
    info = {
        "class": type(tokenizer).__name__,
        "dir": str(model_dir),
        "bos_token": tokenizer.bos_token,
        "eos_token": tokenizer.eos_token,
        "pad_token": tokenizer.pad_token,
        "padding_side": tokenizer.padding_side,
        "ids": ids,
        "eos_token_id_actual": eos_actual,
        "eos_token_id_for_generation": eos_for_generation,
        "chat_template_sha256": template_hash,
        "few_shot": False,
    }
    return tokenizer, info


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def check_lock(lock_path: Path, config: dict, train_path: Path, val_path: Path, train_sha: str, val_sha: str,
               *, ignore_lock: bool) -> dict:
    info: dict[str, Any] = {"path": str(lock_path), "exists": lock_path.exists(), "enforced": False, "overridden": bool(ignore_lock)}
    if not lock_path.exists():
        info["status"] = "missing"
        return info
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ConfigError(f"cannot read data lock {lock_path}: {exc}") from exc
    mismatches = []
    if lock.get("max_seq_length") != config["max_seq_length"]:
        mismatches.append(f"max_seq_length: lock {lock.get('max_seq_length')} vs config {config['max_seq_length']}")
    if lock.get("overlong_policy") != config["overlong_policy"]:
        mismatches.append(f"overlong_policy: lock {lock.get('overlong_policy')} vs config {config['overlong_policy']}")
    if (lock.get("train") or {}).get("sha256") != train_sha:
        mismatches.append(f"train sha256: lock {(lock.get('train') or {}).get('sha256')} vs actual {train_sha}")
    if (lock.get("val") or {}).get("sha256") != val_sha:
        mismatches.append(f"val sha256: lock {(lock.get('val') or {}).get('sha256')} vs actual {val_sha}")
    info["mismatches"] = mismatches
    if mismatches and not ignore_lock:
        raise ConfigError(
            "data.lock.json does not match the current inputs: " + "; ".join(mismatches) +
            ". Re-run validate_data.py --write-lock on the final data, or pass --ignore-lock after reviewing the change."
        )
    info["status"] = "mismatch_ignored" if mismatches else "verified"
    info["enforced"] = not mismatches and not ignore_lock
    info["lock"] = {key: lock.get(key) for key in ("created_at", "contract", "max_seq_length", "overlong_policy")}
    return info


def prepare_dataset(config: dict, resolved: dict, tokenizer, *, logger: RunLogger, ignore_lock: bool) -> dict:
    max_seq = int(config["max_seq_length"])
    policy = config["overlong_policy"]
    train_path = resolved["train_path"]
    val_path = resolved["val_path"]
    for label, path in (("train", train_path), ("val", val_path)):
        if not path.exists():
            raise ConfigError(f"missing {label} data file: {path}")

    train_rows, train_parse_errors = dc.read_jsonl(train_path)
    val_rows, val_parse_errors = dc.read_jsonl(val_path)
    parse_errors = [("train", item) for item in train_parse_errors] + [("val", item) for item in val_parse_errors]
    if parse_errors:
        raise ConfigError(f"{len(parse_errors)} JSONL parse error(s), first: {parse_errors[0]}")
    if not train_rows or not val_rows:
        raise ConfigError(f"empty split: train={len(train_rows)} val={len(val_rows)}")

    train_sha = dc.sha256_file(train_path)
    val_sha = dc.sha256_file(val_path)
    lock_info = check_lock(resolved["lock_path"], config, train_path, val_path, train_sha, val_sha, ignore_lock=ignore_lock)
    if lock_info["status"] == "missing":
        logger(f"WARNING data lock not found at {resolved['lock_path']}; hashes will be recorded in the manifest only")
    elif lock_info["status"] == "mismatch_ignored":
        logger(f"WARNING data lock mismatches ignored: {lock_info['mismatches']}")

    findings = dc.validate_dataset(train_rows, val_rows)
    if findings["errors"]:
        sample = "; ".join(f"{item['split']}/{item['id']}: {item['error']}" for item in findings["row_errors"][:8])
        raise ConfigError(f"data validation failed with {findings['errors']} error(s); first: {sample}")

    def encode_split(rows: list[dict], split: str) -> tuple[list[dict], list[str], list[dict]]:
        encoded: list[dict] = []
        overlong: list[str] = []
        invalid: list[dict] = []
        for row in rows:
            row_id = str(row.get("id"))
            try:
                item = dc.encode_row(row, tokenizer, max_seq)
            except dc.DataContractError as exc:
                invalid.append({"id": row_id, "error": str(exc)})
                continue
            if item["overlong"]:
                overlong.append(row_id)
                continue
            encoded.append(item)
        if invalid:
            raise ConfigError(f"{split}: {len(invalid)} row(s) failed template/tokenization, first: {invalid[0]}")
        return encoded, overlong, invalid

    train_encoded, train_overlong, _ = encode_split(train_rows, "train")
    val_encoded, val_overlong, _ = encode_split(val_rows, "val")
    if policy == "error" and (train_overlong or val_overlong):
        raise ConfigError(f"overlong_policy=error: {len(train_overlong)} train and {len(val_overlong)} val rows exceed {max_seq}")
    if not train_encoded or not val_encoded:
        raise ConfigError(f"no usable rows after length filtering: train={len(train_encoded)} val={len(val_encoded)}")

    def stats(encoded: list[dict], rows: list[dict], overlong: list[str]) -> dict:
        tokens = [item["n_tokens"] for item in encoded]
        supervised = [item["n_supervised"] for item in encoded]
        turns = [item["n_assistant_turns"] for item in encoded]
        return {
            "rows_raw": len(rows),
            "rows_used": len(encoded),
            "rows_overlong_dropped": len(overlong),
            "overlong_ids": overlong[:50],
            "tokens": dc.length_stats(tokens),
            "supervised_tokens": dc.length_stats(supervised),
            "assistant_turns": dc.length_stats(turns),
            "total_tokens": sum(tokens),
            "total_supervised_tokens": sum(supervised),
            "histogram_tokens": dc.length_histogram(tokens),
        }

    train_stats = stats(train_encoded, train_rows, train_overlong)
    val_stats = stats(val_encoded, val_rows, val_overlong)
    if train_overlong:
        pct = 100.0 * len(train_overlong) / len(train_rows)
        logger(f"WARNING dropped {len(train_overlong)} train row(s) ({pct:.1f}%) over max_seq_length={max_seq}")
        if pct > 25.0:
            raise ConfigError(f"{pct:.1f}% of train rows exceed max_seq_length={max_seq}; raise max_seq_length instead of dropping this much data")
    if val_overlong:
        logger(f"WARNING dropped {len(val_overlong)} val row(s) over max_seq_length={max_seq}")

    info = {
        "schema": dc.CONTRACT,
        "max_seq_length": max_seq,
        "overlong_policy": policy,
        "train": {"path": str(train_path), "sha256": train_sha, "bytes": train_path.stat().st_size, **train_stats},
        "val": {"path": str(val_path), "sha256": val_sha, "bytes": val_path.stat().st_size, **val_stats},
        "lock": lock_info,
        "schema_errors": 0,
        "schema_warnings": findings["warnings"],
        "schema_warning_details": findings["row_warnings"][:20],
        "leakage": findings["leakage"],
        "coverage": {
            "train": {key: findings["coverage"]["train"][key] for key in ("sources", "licenses", "categories", "task_types", "apps", "provenances", "kinds", "outcomes", "policy_models", "meta_actions", "tool_call_names", "rows_with_tool_calls", "rows_text_only", "rows_with_reasoning", "finish_tool_calls")},
            "val": {key: findings["coverage"]["val"][key] for key in ("sources", "licenses", "categories", "task_types", "apps", "provenances", "kinds", "outcomes", "policy_models", "meta_actions", "tool_call_names", "rows_with_tool_calls", "rows_text_only", "rows_with_reasoning", "finish_tool_calls")},
        },
        "row_counts": {"train_raw": len(train_rows), "train_used": len(train_encoded), "val_raw": len(val_rows), "val_used": len(val_encoded)},
    }
    return {
        "train_encoded": train_encoded,
        "val_encoded": val_encoded,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "info": info,
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# PyTorch helpers (imported lazily so --dry-run needs no torch)
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # noqa: BLE001
        pass


def collate_rows(rows: list[dict], pad_token_id: int, pad_to_multiple_of: int, max_seq_length: int) -> dict:
    import torch

    lengths = [len(item["input_ids"]) for item in rows]
    max_len = max(lengths)
    target = max_len
    if pad_to_multiple_of and pad_to_multiple_of > 1:
        target = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        if target > max_seq_length and max_len <= max_seq_length:
            target = max_seq_length
    input_ids = torch.full((len(rows), target), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), target), dtype=torch.long)
    labels = torch.full((len(rows), target), -100, dtype=torch.long)
    for index, item in enumerate(rows):
        length = len(item["input_ids"])
        input_ids[index, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[index, :length] = 1
        labels[index, :length] = torch.tensor(item["labels"], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def enable_activation_checkpointing(model) -> None:
    kwargs = {"use_reentrant": False}
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs=kwargs)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def build_tiny_base(config: dict, tokenizer):
    """Build the random tiny LlamaForCausalLM base used by CPU smoke tests (no LoRA attached)."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    vocab_size = max(len(tokenizer), int(config["model"].get("expected_vocab_size", 130560)))
    tiny_cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=int(config["max_seq_length"]),
        rms_norm_eps=1e-6,
        rope_theta=10000,
        tie_word_embeddings=False,
        initializer_range=0.02,
        use_cache=False,
        dtype=torch.float32,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = LlamaForCausalLM(tiny_cfg)
    return model, sum(param.numel() for param in model.parameters())


def build_tiny_model(config: dict, tokenizer):
    """Build a random tiny LlamaForCausalLM with LoRA for CPU smoke tests. Not MiniCPM5 weights."""
    import torch
    from peft import LoraConfig, get_peft_model

    lora_cfg = config["lora"]
    model, total_params = build_tiny_base(config, tokenizer)
    if config["train"].get("gradient_checkpointing"):
        enable_activation_checkpointing(model)
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=list(lora_cfg["target_modules"]),
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
        init_lora_weights=bool(lora_cfg.get("init_lora_weights", True)),
        use_rslora=bool(lora_cfg.get("use_rslora", False)),
        use_dora=bool(lora_cfg.get("use_dora", False)),
        modules_to_save=lora_cfg.get("modules_to_save"),
        fan_in_fan_out=bool(lora_cfg.get("fan_in_fan_out", False)),
    )
    model = get_peft_model(model, peft_config)
    model.config.use_cache = False
    info = describe_lora(model, total_params, "tiny-random-llama64x2")
    return model, info, torch.device("cpu")


def build_real_model(config: dict, model_dir: Path, tokenizer):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise ConfigError("no CUDA GPU is available; the real MiniCPM5-1B BF16 run requires a GPU. Use --dry-run locally or --tiny-model for the CPU smoke test.")
    if not torch.cuda.is_bf16_supported():
        raise ConfigError("this GPU does not report BF16 support; choose an Ampere/Ada/Hopper GPU or a different config")
    dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=False,
        dtype=dtype,
        attn_implementation=config["model"].get("attn_implementation", "sdpa"),
        low_cpu_mem_usage=True,
    )
    total_params = sum(p.numel() for p in model.parameters())
    model.config.use_cache = False
    if config["train"].get("gradient_checkpointing"):
        enable_activation_checkpointing(model)
    lora_cfg = config["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=list(lora_cfg["target_modules"]),
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
        init_lora_weights=bool(lora_cfg.get("init_lora_weights", True)),
        use_rslora=bool(lora_cfg.get("use_rslora", False)),
        use_dora=bool(lora_cfg.get("use_dora", False)),
        modules_to_save=lora_cfg.get("modules_to_save"),
        fan_in_fan_out=bool(lora_cfg.get("fan_in_fan_out", False)),
    )
    init_adapter = lora_cfg.get("init_adapter")
    if init_adapter:
        from peft import PeftModel
        adapter_path = Path(init_adapter).expanduser()
        if not (adapter_path / "adapter_config.json").is_file():
            raise ConfigError(f"lora.init_adapter has no adapter_config.json: {adapter_path}")
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
    else:
        model = get_peft_model(model, peft_config)
    model = model.to("cuda")
    info = describe_lora(model, total_params, "openbmb/MiniCPM5-1B")
    info["init_adapter"] = init_adapter or None
    return model, info, torch.device("cuda")


def describe_lora(model, total_params: int, base_label: str) -> dict:
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    frozen = [(name, param) for name, param in model.named_parameters() if not param.requires_grad]
    trainable_params = sum(param.numel() for _, param in trainable)
    frozen_params = sum(param.numel() for _, param in frozen)
    unexpected = [name for name, _ in trainable if "lora_" not in name]
    if unexpected:
        raise ConfigError(f"unexpected trainable parameters outside LoRA: {unexpected[:8]}")
    by_module: dict[str, int] = {}
    for name, param in trainable:
        parts = name.split(".")
        leaf = next((part for part in reversed(parts) if part in REQUIRED_TARGET_MODULES), None)
        if leaf is None:
            leaf = ".".join(parts[-3:])
        by_module[leaf] = by_module.get(leaf, 0) + param.numel()
    dtypes = sorted({str(param.dtype).replace("torch.", "") for _, param in trainable})
    return {
        "base_label": base_label,
        "total_params_including_adapter": total_params + trainable_params,
        "base_params": frozen_params,
        "trainable_params": trainable_params,
        "trainable_pct_of_base": round(100.0 * trainable_params / max(1, frozen_params), 4),
        "trainable_tensors": len(trainable),
        "trainable_dtypes": dtypes,
        "adapter_bf16_mb": round(trainable_params * 2 / 1e6, 2),
        "adapter_fp32_mb": round(trainable_params * 4 / 1e6, 2),
        "modules": by_module,
        "frozen_base_only": not unexpected,
    }


def make_optimizer_and_scheduler(model, config: dict, total_steps: int, device) -> tuple[Any, Any, list]:
    import torch

    train_cfg = config["train"]
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if not trainable_params:
        raise ConfigError("no trainable parameters after attaching LoRA")
    kwargs: dict[str, Any] = {
        "lr": float(train_cfg["learning_rate"]),
        "betas": (float(train_cfg.get("adam_beta1", 0.9)), float(train_cfg.get("adam_beta2", 0.999))),
        "eps": float(train_cfg.get("adam_epsilon", 1e-8)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.0)),
    }
    optimizer = None
    if device.type == "cuda":
        try:
            optimizer = torch.optim.AdamW(trainable_params, fused=True, **kwargs)
        except Exception:  # noqa: BLE001
            optimizer = None
    if optimizer is None:
        optimizer = torch.optim.AdamW(trainable_params, **kwargs)
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.0))
    warmup_steps = int(round(total_steps * warmup_ratio))
    if warmup_ratio > 0 and warmup_steps == 0 and total_steps > 1:
        warmup_steps = 1
    warmup_steps = min(warmup_steps, max(0, total_steps - 1)) if total_steps > 0 else 0
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.0))
    kind = train_cfg.get("lr_scheduler_type", "cosine")

    def lr_lambda(step: int) -> float:
        if total_steps <= 0:
            return 1.0
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = min(1.0, max(0.0, (step - warmup_steps) / float(total_steps - warmup_steps)))
        if kind == "constant":
            return 1.0
        if kind == "linear":
            return 1.0 - (1.0 - min_lr_ratio) * progress
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler, trainable_params


def evaluate(model, encoded: list[dict], *, batch_size: int, pad_token_id: int, pad_to_multiple_of: int,
             max_seq_length: int, device, logger: RunLogger | None = None) -> dict:
    import torch

    model.eval()
    total_loss_weighted = 0.0
    total_supervised = 0
    total_correct = 0
    total_rows = 0
    started = time.perf_counter()
    with torch.no_grad():
        for offset in range(0, len(encoded), batch_size):
            batch_rows = encoded[offset:offset + batch_size]
            batch = collate_rows(batch_rows, pad_token_id, pad_to_multiple_of, max_seq_length)
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"], use_cache=False)
            loss = outputs.loss
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"non-finite eval loss at row offset {offset}")
            shifted_labels = batch["labels"][:, 1:]
            n_supervised = int((shifted_labels != -100).sum().item())
            total_loss_weighted += float(loss.detach().item()) * n_supervised
            total_supervised += n_supervised
            predictions = outputs.logits[:, :-1, :].argmax(dim=-1)
            mask = shifted_labels != -100
            if mask.any():
                total_correct += int((predictions[mask] == shifted_labels[mask]).sum().item())
            total_rows += len(batch_rows)
            del outputs, loss, predictions
    seconds = time.perf_counter() - started
    if total_supervised == 0:
        raise RuntimeError("eval produced zero supervised tokens")
    loss_value = total_loss_weighted / total_supervised
    metrics = {
        "loss": round(loss_value, 6),
        "perplexity": round(math.exp(min(loss_value, 50.0)), 4),
        "token_accuracy": round(total_correct / total_supervised, 6),
        "rows": total_rows,
        "supervised_tokens": total_supervised,
        "seconds": round(seconds, 2),
    }
    return metrics


def strip_control_tokens(text: str) -> str:
    return CONTROL_TOKEN_RE.sub("", text).strip()


def run_generation_eval(model, tokenizer, val_rows: list[dict], config: dict, device, output_dir: Path,
                        logger: RunLogger, n_samples: int, max_new_tokens: int) -> dict:
    """Greedy next-action check: prompt up to the first assistant turn, compare the generated action."""
    import torch

    if n_samples <= 0:
        return {"samples": 0, "skipped": True}
    eos_ids = list(config["tokenizer"].get("eos_token_id", [1, 130073]))
    pad_id = int(config["tokenizer"].get("pad_token_id", 1))
    records: list[dict] = []
    counts = {"samples": 0, "gold_tool_rows": 0, "gold_text_rows": 0, "parse_ok": 0, "name_match": 0, "args_match": 0, "exact": 0,
              "text_exact": 0, "tool_exact": 0, "generation_errors": 0}
    model.eval()
    started = time.perf_counter()
    with torch.inference_mode():
        for row in val_rows[:n_samples]:
            row_id = str(row.get("id"))
            try:
                prompt_text, first_index = dc.render_prompt_for_generation(row, tokenizer, enable_thinking=False)
                prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
                input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                attention_mask = torch.ones_like(input_ids)
                generated_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
                new_ids = generated_ids[0][len(prompt_ids):].tolist()
                raw = tokenizer.decode(new_ids, skip_special_tokens=False)
                generated = strip_control_tokens(raw)
                gold = row["messages"][first_index]
                comparison = dc.compare_next_action(gold, generated)
                record = {
                    "id": row_id,
                    "prompt_chars": len(prompt_text),
                    "prompt_sha256": dc.sha256_text(prompt_text),
                    "generated": generated,
                    "gold_next": {"content": gold.get("content", ""), "tool_calls": gold.get("tool_calls") or []},
                    "metrics": comparison,
                }
                records.append(record)
                counts["samples"] += 1
                if comparison["kind"] == "tool_call":
                    counts["gold_tool_rows"] += 1
                    counts["parse_ok"] += int(comparison["parse_ok"])
                    counts["name_match"] += int(bool(comparison["name_match"]))
                    counts["args_match"] += int(bool(comparison["args_match"]))
                    counts["tool_exact"] += int(bool(comparison["exact"]))
                else:
                    counts["gold_text_rows"] += 1
                    counts["text_exact"] += int(bool(comparison["exact"]))
                counts["exact"] += int(bool(comparison["exact"]))
            except Exception as exc:  # noqa: BLE001
                counts["generation_errors"] += 1
                logger(f"WARNING generation eval failed for {row_id}: {exc}")
                records.append({"id": row_id, "error": str(exc)})
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    seconds = time.perf_counter() - started
    if output_dir is not None:
        path = output_dir / config["output"].get("generations", "eval_generations.jsonl")
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    tool_rows = counts["gold_tool_rows"]
    text_rows = counts["gold_text_rows"]
    summary = {
        "samples": counts["samples"],
        "gold_tool_rows": tool_rows,
        "gold_text_rows": text_rows,
        "tool_parse_ok": counts["parse_ok"],
        "tool_name_match": counts["name_match"],
        "tool_args_match": counts["args_match"],
        "tool_exact": counts["tool_exact"],
        "text_exact": counts["text_exact"],
        "overall_exact": counts["exact"],
        "overall_exact_rate": round(counts["exact"] / counts["samples"], 4) if counts["samples"] else None,
        "tool_parse_rate": round(counts["parse_ok"] / tool_rows, 4) if tool_rows else None,
        "tool_name_rate": round(counts["name_match"] / tool_rows, 4) if tool_rows else None,
        "tool_args_rate": round(counts["args_match"] / tool_rows, 4) if tool_rows else None,
        "tool_exact_rate": round(counts["tool_exact"] / tool_rows, 4) if tool_rows else None,
        "text_exact_rate": round(counts["text_exact"] / text_rows, 4) if text_rows else None,
        "generation_errors": counts["generation_errors"],
        "seconds": round(seconds, 2),
        "max_new_tokens": max_new_tokens,
        "decoding": "greedy, no-think prompt, first assistant turn only",
        "note": "Small development signal only; not a benchmark or a claim of task success.",
    }
    return summary


def adapter_artifacts(path: Path) -> dict:
    info: dict[str, Any] = {"path": str(path), "exists": path.exists(), "files": {}}
    if not path.exists():
        return info
    for name in ("adapter_config.json", "adapter_model.safetensors", "README.md", "base_model.json"):
        file_path = path / name
        if file_path.exists():
            info["files"][name] = {"bytes": file_path.stat().st_size, "sha256": dc.sha256_file(file_path)}
    return info


def save_adapter(model, path: Path, config: dict, model_info: dict, data_info: dict) -> dict:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path), safe_serialization=True)
    base_meta = {
        "base_model": config["model"]["repo_id"],
        "base_revision": config["model"]["revision"],
        "base_weight_sha256": (config["model"].get("expected_sha256") or {}).get(config["model"].get("weight_file", "")),
        "base_config_sha256": (config["model"].get("expected_sha256") or {}).get("config.json"),
        "tokenizer_json_sha256": (config["model"].get("expected_sha256") or {}).get("tokenizer.json"),
        "chat_template_sha256": (config["model"].get("expected_sha256") or {}).get("chat_template.jinja"),
        "experiment": config["experiment"],
        "lora": {"r": config["lora"]["r"], "alpha": config["lora"]["lora_alpha"], "dropout": config["lora"]["lora_dropout"],
                 "target_modules": config["lora"]["target_modules"]},
        "trainable_params": model_info["trainable_params"],
        "trained_on": {"train_sha256": data_info["train"]["sha256"], "val_sha256": data_info["val"]["sha256"]},
        "note": "Adapter only. Load with the pinned base model and the original tokenizer chat template.",
    }
    atomic_json(path / "base_model.json", base_meta)
    return adapter_artifacts(path)


def prune_checkpoints(output_dir: Path, keep: int) -> None:
    if keep < 0:
        return
    checkpoints = []
    for path in output_dir.iterdir():
        match = re.fullmatch(r"checkpoint-step-(\d+)", path.name)
        if match and path.is_dir():
            checkpoints.append((int(match.group(1)), path))
    checkpoints.sort(key=lambda item: item[0])
    while len(checkpoints) > keep:
        _, path = checkpoints.pop(0)
        shutil.rmtree(path, ignore_errors=True)


# ---------------------------------------------------------------------------
# Dry run and plan
# ---------------------------------------------------------------------------


def compute_plan(config: dict, data_info: dict, max_steps: int) -> dict:
    train_cfg = config["train"]
    n_train = data_info["train"]["rows_used"]
    n_val = data_info["val"]["rows_used"]
    epochs = int(train_cfg["num_train_epochs"])
    batch_size = int(train_cfg["per_device_train_batch_size"])
    accum = int(train_cfg["gradient_accumulation_steps"])
    effective_batch = batch_size * accum
    steps_per_epoch = math.ceil(n_train / effective_batch)
    planned_steps = steps_per_epoch * epochs
    total_steps = min(planned_steps, max_steps) if max_steps and max_steps > 0 else planned_steps
    warmup_steps = int(round(total_steps * float(train_cfg.get("warmup_ratio", 0.0))))
    if float(train_cfg.get("warmup_ratio", 0.0)) > 0 and warmup_steps == 0 and total_steps > 1:
        warmup_steps = 1
    warmup_steps = min(warmup_steps, max(0, total_steps - 1)) if total_steps > 0 else 0
    avg_tokens = data_info["train"]["tokens"]["mean"] or 0
    planned_train_tokens = int(round(n_train * epochs * avg_tokens))
    tokens_seen_estimate = int(round(total_steps * effective_batch * avg_tokens))
    return {
        "train_rows": n_train,
        "val_rows": n_val,
        "epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": accum,
        "effective_batch_size": effective_batch,
        "steps_per_epoch": steps_per_epoch,
        "planned_steps": planned_steps,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "max_steps_override": max_steps or None,
        "planned_train_tokens": planned_train_tokens,
        "tokens_seen_estimate": tokens_seen_estimate,
        "mean_tokens_per_row": avg_tokens,
        "learning_rate": train_cfg["learning_rate"],
        "scheduler": train_cfg.get("lr_scheduler_type", "cosine"),
        "eval_steps": train_cfg.get("eval_steps", 0),
        "save_steps": train_cfg.get("save_steps", 0),
        "save_total_limit": train_cfg.get("save_total_limit", 0),
        "seed": train_cfg.get("seed"),
        "generate_eval_samples": train_cfg.get("generate_eval_samples", 0),
    }


def run_dry_run(config: dict, resolved: dict, args: argparse.Namespace, logger: RunLogger) -> int:
    logger(f"dry-run: experiment={config['experiment']}, config={resolved['config_path']}")
    logger(f"dry-run: model_dir={resolved['model_dir']}")
    logger(f"dry-run: data train={resolved['train_path']} val={resolved['val_path']}")
    logger(f"dry-run: output_dir={resolved['output_dir']} (not created)")
    check_weights = not args.skip_weight_check
    model_info = verify_model_files(resolved["model_dir"], config, check_weights=check_weights, require_weights=check_weights)
    for error in model_info["errors"]:
        logger(f"ERROR {error}")
    if not model_info["ok"]:
        logger("dry-run: FAILED model verification")
        return 1
    if check_weights:
        logger("dry-run: model weight hash verified")
    else:
        logger("dry-run: weight hash skipped (--skip-weight-check); tokenizer/config/template hashes verified")
    tokenizer, tokenizer_info = load_tokenizer(resolved["model_dir"], config)
    logger(f"dry-run: tokenizer {tokenizer_info['class']}, pad={tokenizer_info['pad_token']!r} ({tokenizer_info['ids']['pad_token_id']}), "
           f"im_end={tokenizer_info['ids']['im_end_id']}, template sha256={tokenizer_info['chat_template_sha256'][:16]}...")
    data = prepare_dataset(config, resolved, tokenizer, logger=logger, ignore_lock=args.ignore_lock)
    data_info = data["info"]
    plan = compute_plan(config, data_info, args.max_steps)
    logger(f"dry-run: data train rows {data_info['train']['rows_raw']} (used {data_info['train']['rows_used']}, dropped {data_info['train']['rows_overlong_dropped']}), "
           f"val rows {data_info['val']['rows_raw']} (used {data_info['val']['rows_used']}, dropped {data_info['val']['rows_overlong_dropped']})")
    for split in ("train", "val"):
        stats = data_info[split]["tokens"]
        logger(f"dry-run: {split} tokens mean={stats['mean']} p50={stats['p50']} p95={stats['p95']} p99={stats['p99']} max={stats['max']} "
               f"(max_seq_length={config['max_seq_length']})")
    logger(f"dry-run: lock={data_info['lock'].get('status')}; schema warnings={data_info['schema_warnings']}")
    logger(f"dry-run: plan steps={plan['total_steps']} (per epoch {plan['steps_per_epoch']}, epochs {plan['epochs']}, effective batch {plan['effective_batch_size']}), "
           f"warmup={plan['warmup_steps']}, planned tokens~{plan['planned_train_tokens']}")
    payload = {
        "mode": "dry-run",
        "experiment": config["experiment"],
        "config": str(resolved["config_path"]),
        "model": {"dir": str(resolved["model_dir"]), "verification": model_info},
        "tokenizer": tokenizer_info,
        "data": data_info,
        "plan": plan,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)
    logger("dry-run: OK (no model loaded, no training, no files written)")
    return 0


# ---------------------------------------------------------------------------
# Full training run
# ---------------------------------------------------------------------------


def run_training(config: dict, resolved: dict, args: argparse.Namespace, logger: RunLogger, *, tiny: bool) -> int:
    import torch

    output_dir = resolved["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at, started_local = local_now()
    started_utc = utc_now()
    start_time = time.perf_counter()
    config_sha = dc.sha256_file(resolved["config_path"])
    tokenizer, tokenizer_info = load_tokenizer(resolved["model_dir"], config)

    model_info: dict[str, Any]
    if tiny:
        logger("TINY MODEL SMOKE: CPU, random 2-layer Llama with the real tokenizer; this is not MiniCPM5-1B and produces no usable weights.")
        model_info = verify_model_files(resolved["model_dir"], config, check_weights=False, require_weights=False)
        if not model_info["ok"]:
            raise ConfigError("tiny-model tokenizer directory verification failed: " + "; ".join(model_info["errors"]))
        model_info["tiny_model"] = True
        device = torch.device("cpu")
        set_seed(int(config["train"].get("seed", 42)))
        model, lora_info, device = build_tiny_model(config, tokenizer)
        environment = environment_info(include_torch=True)
    else:
        model_info = verify_model_files(resolved["model_dir"], config, check_weights=True, require_weights=True)
        if not model_info["ok"]:
            raise ConfigError("model verification failed: " + "; ".join(model_info["errors"]))
        logger(f"model weights verified: {config['model']['weight_file']} sha256={model_info['files'][config['model']['weight_file']]['sha256']}")
        device = torch.device("cuda")
        set_seed(int(config["train"].get("seed", 42)))
        model, lora_info, device = build_real_model(config, resolved["model_dir"], tokenizer)
        environment = environment_info(include_torch=True)
        logger(f"GPU: {environment.get('gpu')}")

    logger(f"LoRA: r={config['lora']['r']} alpha={config['lora']['lora_alpha']} dropout={config['lora']['lora_dropout']} "
           f"targets={config['lora']['target_modules']}")
    logger(f"trainable params: {lora_info['trainable_params']:,} ({lora_info['trainable_pct_of_base']}% of base), tensors: {lora_info['trainable_tensors']}, "
           f"dtypes: {lora_info['trainable_dtypes']}, adapter BF16 {lora_info['adapter_bf16_mb']} MB; frozen base: {lora_info['base_params']:,}")

    data = prepare_dataset(config, resolved, tokenizer, logger=logger, ignore_lock=args.ignore_lock)
    data_info = data["info"]
    plan = compute_plan(config, data_info, args.max_steps)
    if plan["total_steps"] <= 0:
        raise ConfigError("plan has zero optimizer steps; check epochs and max-steps")
    logger(f"data: train {data_info['train']['rows_used']} rows / {data_info['train']['total_tokens']:,} tokens; "
           f"val {data_info['val']['rows_used']} rows / {data_info['val']['total_tokens']:,} tokens; max_seq_length={config['max_seq_length']}")
    logger(f"plan: {plan['total_steps']} steps ({plan['steps_per_epoch']} per epoch x {plan['epochs']} epochs, effective batch {plan['effective_batch_size']}), "
           f"warmup {plan['warmup_steps']}, lr {plan['learning_rate']}, scheduler {plan['scheduler']}, seed {plan['seed']}")

    optimizer, scheduler, trainable_params = make_optimizer_and_scheduler(model, config, plan["total_steps"], device)
    pad_token_id = int(config["tokenizer"].get("pad_token_id", 1))
    pad_multiple = int(config["tokenizer"].get("pad_to_multiple_of", 8))
    max_seq = int(config["max_seq_length"])
    train_cfg = config["train"]
    output_cfg = config["output"]
    seed = int(train_cfg.get("seed", 42))
    data_seed = int(train_cfg.get("data_seed", seed))
    gen = torch.Generator()
    gen.manual_seed(data_seed)

    train_log_path = output_dir / output_cfg.get("train_log", "train_log.jsonl")
    if train_log_path.exists():
        train_log_path.unlink()
    manifest_path = output_dir / output_cfg.get("manifest", "run_manifest.json")
    metrics_path = output_dir / output_cfg.get("metrics", "metrics.json")
    resolved_config_path = output_dir / output_cfg.get("resolved_config", "config.resolved.json")

    resolved_payload = {
        "config": config,
        "overrides": {
            "model_dir": str(resolved["model_dir"]),
            "data_dir": str(resolved["data_dir"]),
            "train_path": str(resolved["train_path"]),
            "val_path": str(resolved["val_path"]),
            "output_dir": str(output_dir),
            "lock_path": str(resolved["lock_path"]),
            "max_steps": args.max_steps or None,
            "tiny_model": tiny,
            "ignore_lock": bool(args.ignore_lock),
            "skip_generate_eval": bool(args.skip_generate_eval),
        },
        "config_path": str(resolved["config_path"]),
        "config_sha256": config_sha,
    }
    atomic_json(resolved_config_path, resolved_payload)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "experiment": config["experiment"],
        "status": "running",
        "mode": "tiny-model-smoke" if tiny else "bf16-lora",
        "started_at": started_at,
        "started_at_local": started_local,
        "started_at_utc": started_utc,
        "finished_at": None,
        "finished_at_local": None,
        "duration_seconds": None,
        "config_path": str(resolved["config_path"]),
        "config_sha256": config_sha,
        "git": git_info(),
        "model": {"repo_id": config["model"]["repo_id"], "revision": config["model"]["revision"], **model_info},
        "tokenizer": tokenizer_info,
        "data": data_info,
        "lora": {"config": config["lora"], **lora_info},
        "training": {
            "plan": plan,
            "device": str(device),
            "optimizer": train_cfg.get("optimizer", "adamw_torch"),
            "bf16": bool(train_cfg.get("bf16")),
            "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing")),
            "effective_batch_size": plan["effective_batch_size"],
            "seed": seed,
            "data_seed": data_seed,
            "max_grad_norm": train_cfg.get("max_grad_norm"),
            "learning_rate": train_cfg["learning_rate"],
            "warmup_steps": plan["warmup_steps"],
            "total_steps": plan["total_steps"],
        },
        "environment": environment,
        "evaluation": {
            "eval_at_start": bool(train_cfg.get("eval_at_start", True)),
            "eval_steps": train_cfg.get("eval_steps", 0),
            "save_steps": train_cfg.get("save_steps", 0),
            "save_total_limit": train_cfg.get("save_total_limit", 0),
            "generate_eval_samples": 0 if args.skip_generate_eval else int(train_cfg.get("generate_eval_samples", 0)),
            "generate_max_new_tokens": int(train_cfg.get("generate_max_new_tokens", 192)),
        },
        "metrics": {"base_val": None, "history": [], "best": None, "final": None, "generation_eval": None},
        "artifacts": {"output_dir": str(output_dir), "adapter_final": None, "adapter_best": None, "adapter_interrupted": None,
                      "checkpoints": [], "train_log": str(train_log_path), "resolved_config": str(resolved_config_path),
                      "metrics": str(metrics_path), "manifest": str(manifest_path), "generations": None},
        "errors": [],
    }

    def write_manifest(status: str | None = None) -> None:
        if status:
            manifest["status"] = status
        if manifest["status"] in ("completed", "failed", "interrupted"):
            manifest["finished_at"] = local_now()[0]
            manifest["finished_at_local"] = local_now()[1]
            manifest["duration_seconds"] = round(time.perf_counter() - start_time, 2)
        if torch.cuda.is_available():
            manifest["environment"]["vram"] = {
                "max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "max_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
            }
        atomic_json(manifest_path, manifest)

    write_manifest("running")
    logger(f"manifest: {manifest_path}")
    logger(f"resolved config: {resolved_config_path}")

    history = manifest["metrics"]["history"]
    adapter_final_info: dict | None = None
    adapter_best_info: dict | None = None
    adapter_interrupted_info: dict | None = None
    generation_summary: dict | None = None
    global_step = 0
    last_eval_step = -1
    best_val_loss = float("inf")
    best_step: int | None = None
    last_eval_metrics: dict | None = None
    tokens_seen = 0
    supervised_seen = 0
    start_training = time.perf_counter()

    def record_eval(step: int, epoch: int, tag: str, do_save_best: bool) -> dict:
        nonlocal best_val_loss, best_step, last_eval_metrics, adapter_best_info, last_eval_step
        metrics = evaluate(
            model, data["val_encoded"], batch_size=int(train_cfg.get("eval_batch_size", 2)),
            pad_token_id=pad_token_id, pad_to_multiple_of=pad_multiple, max_seq_length=max_seq, device=device,
        )
        entry = {"step": step, "epoch": epoch, "tag": tag, **metrics}
        history.append(entry)
        last_eval_metrics = entry
        last_eval_step = step
        logger(f"eval [{tag}] step {step}/{plan['total_steps']}: loss={metrics['loss']} ppl={metrics['perplexity']} "
               f"token_acc={metrics['token_accuracy']} rows={metrics['rows']} secs={metrics['seconds']}")
        append_jsonl(train_log_path, {"event": "eval", **entry})
        if do_save_best and metrics["loss"] < best_val_loss:
            best_val_loss = metrics["loss"]
            best_step = step
            best_dir = output_dir / "adapter_best"
            adapter_best_info = save_adapter(model, best_dir, config, lora_info, data_info)
            manifest["metrics"]["best"] = {"step": step, "epoch": epoch, "metrics": {key: value for key, value in metrics.items() if key not in ("tag",)}}
            manifest["artifacts"]["adapter_best"] = adapter_best_info
            logger(f"new best val loss {metrics['loss']} at step {step}; saved {best_dir}")
            append_jsonl(train_log_path, {"event": "save_best", "step": step, "val_loss": metrics["loss"], "path": str(best_dir)})
        write_manifest("running")
        return metrics

    model.train()
    optimizer.zero_grad(set_to_none=True)

    try:
        if train_cfg.get("eval_at_start", True):
            logger("evaluating base adapter state (LoRA B is zero, so this is the base model) ...")
            base_metrics = evaluate(
                model, data["val_encoded"], batch_size=int(train_cfg.get("eval_batch_size", 2)),
                pad_token_id=pad_token_id, pad_to_multiple_of=pad_multiple, max_seq_length=max_seq, device=device,
            )
            manifest["metrics"]["base_val"] = base_metrics
            logger(f"base val: loss={base_metrics['loss']} ppl={base_metrics['perplexity']} token_acc={base_metrics['token_accuracy']}")
            append_jsonl(train_log_path, {"event": "eval_base", **base_metrics})
            model.train()

        n_train = len(data["train_encoded"])
        batch_size = int(train_cfg["per_device_train_batch_size"])
        accum = int(train_cfg["gradient_accumulation_steps"])
        epochs = int(train_cfg["num_train_epochs"])
        eval_steps = int(train_cfg.get("eval_steps", 0))
        save_steps = int(train_cfg.get("save_steps", 0))
        save_limit = int(train_cfg.get("save_total_limit", 0))
        logging_steps = int(train_cfg.get("logging_steps", 5))
        max_steps = int(plan["total_steps"])
        stop = False

        for epoch in range(1, epochs + 1):
            if stop:
                break
            permutation = torch.randperm(n_train, generator=gen).tolist()
            micro_batches = [permutation[offset:offset + batch_size] for offset in range(0, n_train, batch_size)]
            n_groups = math.ceil(len(micro_batches) / accum)
            logger(f"epoch {epoch}/{epochs}: {len(micro_batches)} micro-batches, {n_groups} optimizer steps")
            for group_index in range(n_groups):
                if global_step >= max_steps:
                    stop = True
                    break
                group = micro_batches[group_index * accum:(group_index + 1) * accum]
                optimizer.zero_grad(set_to_none=True)
                step_loss_sum = 0.0
                step_supervised = 0
                step_input_tokens = 0
                step_micro = len(group)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                step_started = time.perf_counter()
                for micro in group:
                    batch = collate_rows([data["train_encoded"][index] for index in micro], pad_token_id, pad_multiple, max_seq)
                    batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
                    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"], use_cache=False)
                    loss = outputs.loss
                    if not torch.isfinite(loss).item():
                        raise RuntimeError(f"non-finite train loss at step {global_step + 1}")
                    n_supervised = int((batch["labels"][:, 1:] != -100).sum().item())
                    (loss / float(step_micro)).backward()
                    step_loss_sum += float(loss.detach().item()) * n_supervised
                    step_supervised += n_supervised
                    step_input_tokens += int(batch["attention_mask"].sum().item())
                    del outputs, loss, batch
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(train_cfg.get("max_grad_norm", 1.0))).item())
                lr = float(optimizer.param_groups[0]["lr"])
                optimizer.step()
                scheduler.step()
                global_step += 1
                tokens_seen += step_input_tokens
                supervised_seen += step_supervised
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                step_seconds = time.perf_counter() - step_started
                step_loss = step_loss_sum / max(1, step_supervised)
                epoch_end = group_index == n_groups - 1
                is_last = global_step >= max_steps
                if global_step % logging_steps == 0 or global_step == 1 or is_last or epoch_end:
                    tokens_per_sec = step_input_tokens / max(step_seconds, 1e-9)
                    logger(f"step {global_step}/{max_steps} epoch {epoch}: loss={step_loss:.4f} lr={lr:.3e} grad_norm={grad_norm:.3f} "
                           f"tokens={step_input_tokens} supervised={step_supervised} tok/s={tokens_per_sec:.0f} secs={step_seconds:.2f}")
                    append_jsonl(train_log_path, {
                        "event": "train", "step": global_step, "epoch": epoch, "loss": round(step_loss, 6), "lr": lr,
                        "grad_norm": round(grad_norm, 4), "input_tokens": step_input_tokens, "supervised_tokens": step_supervised,
                        "tokens_per_second": round(tokens_per_sec, 1), "seconds": round(step_seconds, 3),
                    })
                due_eval = epoch_end or is_last or (eval_steps > 0 and global_step % eval_steps == 0)
                if due_eval and global_step != last_eval_step:
                    record_eval(global_step, epoch, "epoch-end" if epoch_end else "step", do_save_best=True)
                due_save = save_limit > 0 and ((save_steps > 0 and global_step % save_steps == 0) or epoch_end or is_last)
                if due_save:
                    save_dir = output_dir / f"checkpoint-step-{global_step}"
                    info = save_adapter(model, save_dir, config, lora_info, data_info)
                    manifest["artifacts"]["checkpoints"].append(info)
                    prune_checkpoints(output_dir, save_limit)
                    logger(f"saved checkpoint {save_dir}")
                    append_jsonl(train_log_path, {"event": "save_checkpoint", "step": global_step, "path": str(save_dir)})
                    write_manifest("running")
                if is_last:
                    stop = True
                    break

        if last_eval_step != global_step:
            record_eval(global_step, epochs, "final", do_save_best=True)

        final_dir = output_dir / "adapter_final"
        adapter_final_info = save_adapter(model, final_dir, config, lora_info, data_info)
        manifest["artifacts"]["adapter_final"] = adapter_final_info
        logger(f"saved final adapter: {final_dir}")

        if not args.skip_generate_eval and int(train_cfg.get("generate_eval_samples", 0)) > 0:
            logger(f"running greedy next-action generation check on {min(int(train_cfg['generate_eval_samples']), len(data['val_rows']))} val rows ...")
            try:
                generation_summary = run_generation_eval(
                    model, tokenizer, data["val_rows"], config, device, output_dir, logger,
                    n_samples=int(train_cfg.get("generate_eval_samples", 0)),
                    max_new_tokens=int(train_cfg.get("generate_max_new_tokens", 192)),
                )
                manifest["metrics"]["generation_eval"] = generation_summary
                manifest["artifacts"]["generations"] = str(output_dir / output_cfg.get("generations", "eval_generations.jsonl"))
                logger(f"generation check: exact {generation_summary.get('overall_exact')}/{generation_summary.get('samples')} "
                       f"(tool parse {generation_summary.get('tool_parse_rate')}, name {generation_summary.get('tool_name_rate')}, args {generation_summary.get('tool_args_rate')})")
            except Exception as exc:  # noqa: BLE001
                generation_summary = {"error": str(exc), "samples": 0}
                manifest["metrics"]["generation_eval"] = generation_summary
                manifest["errors"].append(f"generation eval failed: {exc}")
                logger(f"WARNING generation eval failed (training and adapter are intact): {exc}")

        if last_eval_metrics is not None:
            manifest["metrics"]["final"] = {key: value for key, value in last_eval_metrics.items() if key not in ("tag",)}
        manifest["training"]["completed_steps"] = global_step
        manifest["training"]["tokens_seen"] = tokens_seen
        manifest["training"]["supervised_tokens_seen"] = supervised_seen
        manifest["training"]["elapsed_seconds"] = round(time.perf_counter() - start_training, 2)
        manifest["training"]["mean_input_tokens_per_second"] = round(tokens_seen / max(1e-9, manifest["training"]["elapsed_seconds"]), 1)
        manifest["training"]["best_step"] = best_step
        manifest["artifacts"]["checkpoints"] = [
            info for info in (adapter_artifacts(path) for path in sorted(output_dir.glob("checkpoint-step-*")) if path.is_dir())
        ]
        write_manifest("completed")

        metrics_payload = {
            "experiment": config["experiment"],
            "status": "completed",
            "mode": manifest["mode"],
            "base_val": manifest["metrics"]["base_val"],
            "final_val": manifest["metrics"]["final"],
            "best_val": manifest["metrics"]["best"],
            "generation_eval": manifest["metrics"]["generation_eval"],
            "history": history,
            "training": manifest["training"],
            "data": {
                "train_sha256": data_info["train"]["sha256"], "val_sha256": data_info["val"]["sha256"],
                "train_rows_used": data_info["train"]["rows_used"], "val_rows_used": data_info["val"]["rows_used"],
                "train_tokens": data_info["train"]["total_tokens"], "val_tokens": data_info["val"]["total_tokens"],
                "max_seq_length": max_seq, "overlong_policy": config["overlong_policy"],
            },
            "artifacts": manifest["artifacts"],
        }
        atomic_json(metrics_path, metrics_payload)
        logger(f"wrote metrics: {metrics_path}")
        peak = (manifest.get("environment") or {}).get("vram") or {}
        logger(f"completed {global_step} optimizer steps in {manifest['training']['elapsed_seconds']} s; "
               f"final val loss={manifest['metrics']['final']['loss'] if manifest['metrics']['final'] else None}; "
               f"best step={best_step} loss={best_val_loss if best_step is not None else None}; "
               f"peak GPU allocated={peak.get('max_allocated_gb')} GB reserved={peak.get('max_reserved_gb')} GB")
        logger("NOTE: this script does not stop or terminate the pod. Stop billing separately after downloading artifacts.")
        return 0

    except KeyboardInterrupt:
        logger("interrupted; saving adapter_interrupted if any step completed")
        if global_step > 0:
            try:
                adapter_interrupted_info = save_adapter(model, output_dir / "adapter_interrupted", config, lora_info, data_info)
                manifest["artifacts"]["adapter_interrupted"] = adapter_interrupted_info
            except Exception as exc:  # noqa: BLE001
                logger(f"WARNING could not save interrupted adapter: {exc}")
        manifest["training"]["completed_steps"] = global_step
        manifest["training"]["tokens_seen"] = tokens_seen
        manifest["training"]["elapsed_seconds"] = round(time.perf_counter() - start_training, 2)
        manifest["errors"].append("interrupted")
        write_manifest("interrupted")
        return 130
    except Exception as exc:  # noqa: BLE001
        logger(f"ERROR {type(exc).__name__}: {exc}")
        logger(traceback.format_exc())
        if global_step > 0:
            try:
                adapter_interrupted_info = save_adapter(model, output_dir / "adapter_interrupted", config, lora_info, data_info)
                manifest["artifacts"]["adapter_interrupted"] = adapter_interrupted_info
            except Exception as save_exc:  # noqa: BLE001
                logger(f"WARNING could not save interrupted adapter: {save_exc}")
        manifest["training"]["completed_steps"] = global_step
        manifest["training"]["tokens_seen"] = tokens_seen
        manifest["training"]["elapsed_seconds"] = round(time.perf_counter() - start_training, 2)
        manifest["errors"].append(f"{type(exc).__name__}: {exc}")
        write_manifest("failed")
        raise


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config).resolve()
    logger = RunLogger(None)
    try:
        config = load_config(config_path)
        validate_config(config)
        resolved = resolve_runtime(args, config, config_path)
        assert_output_safe(resolved["output_dir"], resolved["model_dir"])
        if args.skip_weight_check and not (args.dry_run or args.tiny_model):
            raise ConfigError("--skip-weight-check is only allowed with --dry-run or --tiny-model")
        logger = RunLogger(resolved["output_dir"] if not args.dry_run else None)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        try:
            return run_dry_run(config, resolved, args, logger)
        except ConfigError as exc:
            logger(f"ERROR: {exc}")
            return 2

    try:
        return run_training(config, resolved, args, logger, tiny=args.tiny_model)
    except ConfigError as exc:
        logger(f"ERROR: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
