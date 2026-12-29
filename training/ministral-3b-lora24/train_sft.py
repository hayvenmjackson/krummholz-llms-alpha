"""LoRA SFT for the Allagash comparison on Ministral 3 3B Instruct 2512 (BF16).

Uses the model's own Mistral chat template and assistant-token mask. Text-only:
screenshots and the vision tower are not used. The adapter is saved, never the base.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.json"


def local_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def log(message: str, handle) -> None:
    line = f"{local_iso()} {message}"
    print(line, flush=True)
    handle.write(line + "\n")
    handle.flush()


def encode_row(row, tokenizer, max_seq_length: int):
    enc = tokenizer.apply_chat_template(
        row["messages"], tools=row.get("tools") or None, tokenize=True,
        return_assistant_tokens_mask=True, add_generation_prompt=False)
    ids = list(enc["input_ids"])
    mask = list(enc["assistant_masks"])
    if len(ids) > max_seq_length:
        return None, len(ids), sum(mask)
    labels = [token if m else -100 for token, m in zip(ids, mask)]
    return {"id": row["id"], "input_ids": ids, "labels": labels, "assistant_tokens": sum(mask)}, len(ids), sum(mask)


def collate(rows, pad_id: int, pad_to_multiple_of: int):
    longest = max(len(row["input_ids"]) for row in rows)
    if pad_to_multiple_of > 1:
        longest = ((longest + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
    input_ids, labels, attention = [], [], []
    for row in rows:
        pad = longest - len(row["input_ids"])
        input_ids.append(row["input_ids"] + [pad_id] * pad)
        labels.append(row["labels"] + [-100] * pad)
        attention.append([1] * len(row["input_ids"]) + [0] * pad)
    return {"input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)}


@torch.no_grad()
def evaluate(model, rows, pad_id, pad_to_multiple_of, batch_size):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for start in range(0, len(rows), batch_size):
        batch = collate(rows[start:start + batch_size], pad_id, pad_to_multiple_of)
        batch = {key: value.to("cuda") for key, value in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite eval loss")
        tokens = int((batch["labels"] != -100).sum().item())
        total_loss += float(loss.detach().item()) * tokens
        total_tokens += tokens
        del outputs, loss
    model.train()
    loss_value = total_loss / max(1, total_tokens)
    return {"loss": round(loss_value, 6), "perplexity": round(math.exp(min(loss_value, 50.0)), 4),
            "supervised_tokens": total_tokens}


def build_model(config):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    model_dir = Path(config["model"]["local_dir"])
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True,
                                              fix_mistral_regex=bool(config["tokenizer"].get("fix_mistral_regex", True)))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation=config["model"].get("attn_implementation", "sdpa"),
        low_cpu_mem_usage=True)
    model.config.use_cache = False
    if config["train"].get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    lora_cfg = config["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"], lora_alpha=lora_cfg["lora_alpha"], lora_dropout=lora_cfg["lora_dropout"],
        target_modules=list(lora_cfg["target_modules"]), bias="none", task_type="CAUSAL_LM",
        init_lora_weights=True, use_rslora=False, use_dora=False)
    model = get_peft_model(model, peft_config)
    model = model.to("cuda")
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    trainable_params = sum(param.numel() for _, param in trainable)
    base_params = sum(param.numel() for _, param in model.named_parameters() if not param.requires_grad)
    unexpected = [name for name, _ in trainable if "lora_" not in name]
    if unexpected:
        raise RuntimeError(f"unexpected trainable parameters: {unexpected[:8]}")
    lora_modules = {}
    for name, param in trainable:
        parts = name.split(".")
        leaf = next((part for part in reversed(parts) if part in {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}), name)
        lora_modules[leaf] = lora_modules.get(leaf, 0) + param.numel()
    info = {"trainable_params": trainable_params, "base_params": base_params,
            "trainable_pct": round(100.0 * trainable_params / max(1, base_params), 4),
            "trainable_tensors": len(trainable), "lora_modules": lora_modules,
            "base_model": "mistralai/Ministral-3-3B-Instruct-2512-BF16",
            "architecture": type(model.get_base_model()).__name__}
    return model, tokenizer, info


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config_path = Path(args.config).expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data_dir = Path(config["data"]["dir"])
    out_dir = Path(config["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    max_seq = int(config["max_seq_length"])
    train_cfg = config["train"]
    rows_train = load_jsonl(data_dir / "train.jsonl")
    rows_val = load_jsonl(data_dir / "val.jsonl")
    print(f"loaded {len(rows_train)} train, {len(rows_val)} val", flush=True)
    if args.dry_run:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config["model"]["local_dir"], local_files_only=True,
                                                  fix_mistral_regex=bool(config["tokenizer"].get("fix_mistral_regex", True)))
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        encoded, dropped = [], 0
        for row in rows_train:
            item, length, supervised = encode_row(row, tokenizer, max_seq)
            if item is None:
                dropped += 1
            else:
                encoded.append(item)
        lengths = [len(x["input_ids"]) for x in encoded]
        print(json.dumps({"train": len(rows_train), "kept": len(encoded), "dropped": dropped,
                          "max_length": max(lengths), "mean_length": round(sum(lengths) / len(lengths), 1),
                          "assistant_tokens": sum(x["assistant_tokens"] for x in encoded)}, indent=2))
        return 0
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    model, tokenizer, model_info = build_model(config)
    pad_id = tokenizer.pad_token_id
    pad_multiple = int(config["tokenizer"].get("pad_to_multiple_of", 8))
    encoded_train, encoded_val, dropped_train, dropped_val = [], [], 0, 0
    for row in rows_train:
        item, _, _ = encode_row(row, tokenizer, max_seq)
        if item is None:
            dropped_train += 1
        else:
            encoded_train.append(item)
    for row in rows_val:
        item, _, _ = encode_row(row, tokenizer, max_seq)
        if item is None:
            dropped_val += 1
        else:
            encoded_val.append(item)
    lengths = [len(x["input_ids"]) for x in encoded_train]
    print(json.dumps({"train": len(rows_train), "kept": len(encoded_train), "dropped": dropped_train,
                      "val_kept": len(encoded_val), "val_dropped": dropped_val,
                      "max_length": max(lengths), "mean_length": round(sum(lengths) / len(lengths), 1),
                      "assistant_tokens": sum(x["assistant_tokens"] for x in encoded_train)}, indent=2), flush=True)
    epochs = int(train_cfg["num_train_epochs"])
    batch_size = int(train_cfg["per_device_train_batch_size"])
    accum = int(train_cfg["gradient_accumulation_steps"])
    effective = batch_size * accum
    steps_per_epoch = max(1, len(encoded_train) // effective)
    total_steps = steps_per_epoch * epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=float(train_cfg["learning_rate"]), betas=(0.9, 0.999), eps=1e-8,
                                  weight_decay=float(train_cfg.get("weight_decay", 0.0)))
    warmup = max(1, int(total_steps * float(train_cfg.get("warmup_ratio", 0.03))))

    def lr_at(step):
        if step < warmup:
            return float(train_cfg["learning_rate"]) * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return float(train_cfg["learning_rate"]) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    train_handle = open(log_path, "a", encoding="utf-8")
    started = time.time()
    log(f"start train rows={len(encoded_train)} val={len(encoded_val)} steps={total_steps} effective_batch={effective}", train_handle)
    rng = random.Random(int(train_cfg.get("seed", 42)))
    order = list(range(len(encoded_train)))
    rng.shuffle(order)
    model.train()
    best_loss = None
    best_step = None
    global_step = 0
    log_rows = []
    epoch_history = []
    if train_cfg.get("eval_at_start", True):
        metrics = evaluate(model, encoded_val, pad_id, pad_multiple, int(train_cfg.get("eval_batch_size", 1)))
        log(f"eval step=0 {json.dumps(metrics)}", train_handle)
        epoch_history.append({"step": 0, "epoch": 0, **metrics})
    for epoch in range(1, epochs + 1):
        order = list(range(len(encoded_train)))
        rng.shuffle(order)
        step_in_epoch = 0
        pending = 0
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(order), batch_size):
            batch_rows = [encoded_train[index] for index in order[start:start + batch_size]]
            batch = collate(batch_rows, pad_id, pad_multiple)
            batch = {key: value.to("cuda") for key, value in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / accum
            loss.backward()
            pending += 1
            if pending >= accum or start + batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("max_grad_norm", 1.0)))
                for group in optimizer.param_groups:
                    group["lr"] = lr_at(global_step)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                pending = 0
                if global_step % 5 == 0 or global_step == total_steps:
                    line = f"train step={global_step} loss={float(loss.detach().item()) * accum:.6f} lr={lr_at(global_step):.8f} epoch={epoch}"
                    log(line, train_handle)
                    log_rows.append({"step": global_step, "loss": round(float(loss.detach().item()) * accum, 6),
                                     "lr": lr_at(global_step), "epoch": epoch})
            del outputs, loss, batch
            step_in_epoch += 1
        metrics = evaluate(model, encoded_val, pad_id, pad_multiple, int(train_cfg.get("eval_batch_size", 1)))
        log(f"eval epoch={epoch} step={global_step} {json.dumps(metrics)}", train_handle)
        epoch_history.append({"step": global_step, "epoch": epoch, **metrics})
        adapter_dir = out_dir / f"adapter_epoch{epoch}"
        model.save_pretrained(str(adapter_dir), safe_serialization=True)
        (adapter_dir / "base_model.json").write_text(json.dumps({
            "base_model": model_info["base_model"], "base_model_url": "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16",
            "base_license": "Apache 2.0", "adapter": "LoRA r=24", "created_by": "Krummholz AI",
            "purpose": "Allagash identity-repair, computer-use and memory comparison; not a product release"}, indent=2) + "\n", encoding="utf-8")
        if best_loss is None or metrics["loss"] < best_loss:
            best_loss, best_step = metrics["loss"], global_step
            model.save_pretrained(str(out_dir / "adapter_best"), safe_serialization=True)
            (out_dir / "adapter_best" / "base_model.json").write_text((adapter_dir / "base_model.json").read_text(encoding="utf-8"), encoding="utf-8")
            log(f"best updated step={best_step} loss={best_loss}", train_handle)
    model.save_pretrained(str(out_dir / "adapter_final"), safe_serialization=True)
    (out_dir / "adapter_final" / "base_model.json").write_text((out_dir / "adapter_epoch1" / "base_model.json").read_text(encoding="utf-8"), encoding="utf-8")
    runtime = time.time() - started
    metrics = {"experiment": config["experiment"], "base_model": model_info["base_model"],
               "model": model_info, "data": {"train_rows": len(rows_train), "train_kept": len(encoded_train),
               "train_dropped_overlong": dropped_train, "val_rows": len(rows_val), "val_kept": len(encoded_val),
               "val_dropped_overlong": dropped_val, "max_length": max(lengths),
               "mean_length": round(sum(lengths) / len(lengths), 1),
               "assistant_tokens": sum(x["assistant_tokens"] for x in encoded_train)},
               "train": {**{k: train_cfg[k] for k in ("num_train_epochs", "per_device_train_batch_size",
                          "gradient_accumulation_steps", "learning_rate", "seed") if k in train_cfg},
                         "steps": global_step, "effective_batch": effective},
               "best": {"step": best_step, "loss": best_loss},
               "epochs": epoch_history, "runtime_seconds": round(runtime, 1),
               "finished": utc_now(), "config": str(config_path)}
    write_json(out_dir / "metrics.json", metrics)
    manifest = {"experiment": config["experiment"], "started": utc_now(), "finished": utc_now(),
                "git_commit": os.environ.get("GIT_COMMIT", ""), "model": model_info,
                "data": metrics["data"], "train": metrics["train"], "best": metrics["best"],
                "epochs": epoch_history, "runtime_seconds": round(runtime, 1),
                "artifacts": {"adapter_best": str(out_dir / "adapter_best"), "adapter_final": str(out_dir / "adapter_final")}}
    write_json(out_dir / "run_manifest.json", manifest)
    with open(out_dir / "train_log.jsonl", "w", encoding="utf-8") as handle:
        for row in log_rows:
            handle.write(json.dumps(row) + "\n")
    train_handle.close()
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
