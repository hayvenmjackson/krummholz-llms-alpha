"""One complete, reproducible epoch of generation-3 multimodal adapter SFT."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from atlantic_gen3 import configure, digest, load_gen3, verified_system
from target_data import encode_row, generate_public


def write(path, doc):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, path)


def samples(files):
    result = []
    seen = set()
    for path in files:
        for line in path.read_bytes().splitlines():
            row = json.loads(line)
            if row["id"] in seen or row.get("split", "train") != "train":
                raise ValueError(f"Duplicate or nontraining ID in training mix: {row['id']}")
            seen.add(row["id"])
            result.append((row, path.parent))
    if not result:
        raise ValueError("Empty training cohort")
    return result


def setup_processor(processor, max_pixels):
    from dataclasses import is_dataclass, replace
    size = processor.image_processor.size
    processor.image_processor.size = (replace(size, longest_edge=max_pixels) if is_dataclass(size)
                                     else {**size, "longest_edge": max_pixels})


def inventory(processor, data, args, system):
    config = dict(files=[digest(path) for path in args.dataset], system=digest(args.system),
                  max_pixels=args.max_pixels, max_length=args.max_length, encoder=digest(Path(__file__).with_name("target_data.py")))
    if args.inventory.exists():
        receipt = json.loads(args.inventory.read_bytes())
        if receipt["config"] != config or [r["id"] for r in receipt["rows"]] != [r["id"] for r, _ in data]:
            raise ValueError("Cached inventory differs from the requested generation-3 dataset or processing configuration")
        return receipt
    rows = []
    for row, root in data:
        features = encode_row(processor, row, system, root, args.max_length)
        visual = features.get("image_grid_thw")
        rows.append(dict(id=row["id"], visual=visual is not None, tokens=features["input_ids"].numel(),
                         supervised=int((features["labels"] != -100).sum()),
                         visual_tokens=0 if visual is None else int(visual.prod()) // processor.image_processor.merge_size**2))
    receipt = dict(config=config, rows=rows, total_tokens=sum(r["tokens"] for r in rows),
                   supervised_tokens=sum(r["supervised"] for r in rows), visual_tokens=sum(r["visual_tokens"] for r in rows),
                   image_examples=sum(r["visual"] for r in rows))
    args.inventory.parent.mkdir(parents=True, exist_ok=True)
    write(args.inventory, receipt)
    return receipt


def lora_model(model, rank):
    from peft import LoraConfig, get_peft_model
    import re

    text = r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    last = model.config.vision_config.depth
    tail = "|".join(str(i) for i in range(last - 4, last))
    visual = rf"model\.visual\.(merger\.(linear_fc1|linear_fc2)|blocks\.({tail})\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))"
    target = f"({text}|{visual})"
    matched = [n for n, m in model.named_modules() if re.fullmatch(target, n) and isinstance(m, torch.nn.Linear)]
    if not any(".merger." in n for n in matched) or not any(".attn.qkv" in n for n in matched) or not any(".mlp.down_proj" in n for n in matched):
        raise ValueError("Expected Atlantic vision tower, merger and language modules were not found")
    result = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2*rank, lora_dropout=0, target_modules=matched, bias="none"))
    result.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    result.config.use_cache = False
    return result, matched


def backward(model, processor, item, system, args, divisor=1):
    row, root = item
    features = encode_row(processor, row, system, root, args.max_length).to(model.device)
    loss = model(**features, use_cache=False).loss
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite training loss at {row['id']}")
    (loss / divisor).backward()
    return float(loss.detach())


def qualify(model, processor, data, summary, system, args, optimizer):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    strata = defaultdict(list)
    for i, row in enumerate(summary["rows"]):
        strata["vision" if row["visual"] else "text"].append(i)
    if set(strata) != {"vision", "text"}:
        raise ValueError("Qualification needs both image and text inputs")
    original = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    times = {}
    projected = 0
    # Warm one batch of each modality, then measure short, medium, long and maximum-length examples.
    for kind, members in strata.items():
        ordered = sorted(members, key=lambda i: summary["rows"][i]["tokens"])
        measurements = []
        for quantile in (.5, .167, .5, .833, 1.0):
            i = ordered[round((len(ordered) - 1) * quantile)]
            torch.cuda.synchronize()
            start = time.monotonic()
            loss = backward(model, processor, data[i], system, args)
            if kind == "vision":
                grads = [p.grad for n, p in model.named_parameters() if ".visual." in n and p.grad is not None]
                if not any(g.abs().max().item() > 0 for g in grads):
                    raise ValueError("Real image batch produced no vision-adapter gradient")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            measurements.append(dict(id=data[i][0]["id"], loss=loss, seconds=time.monotonic()-start))
            print(json.dumps({"timing": kind, **measurements[-1]}), flush=True)
        times[kind] = measurements
        projected += len(members) * sum(x["seconds"] for x in measurements[1:4]) / 3
    # Save and read back the disposable probe adapter to verify private checkpoint serialization.
    from safetensors.torch import load
    probe = args.out / "qualification-only"
    probe.mkdir(exist_ok=True)
    model.save_pretrained(probe)
    saved = load((probe / "adapter_model.safetensors").read_bytes())
    current = get_peft_model_state_dict(model)
    if set(saved) != set(current) or not all(torch.equal(v, current[k].detach().cpu()) for k, v in saved.items()):
        raise ValueError("Probe adapter did not survive a safe-serialization round trip")
    del saved, current
    set_peft_model_state_dict(model, original)
    if not all(torch.equal(v.detach().cpu(), original[k]) for k, v in get_peft_model_state_dict(model).items()):
        raise ValueError("Disposable qualification updates were not fully restored")
    optimizer.state.clear()
    return dict(seconds_by_sample=times, approximate_epoch_seconds=projected,
                conservative_epoch_seconds=math.ceil(projected*1.25), peak_gpu_bytes=torch.cuda.max_memory_allocated())


def save_checkpoint(model, optimizer, out, cursor, identity):
    final = out / f"checkpoint-{cursor:07d}"
    # A checkpoint is eligible for resume only after its atomic rename.
    if final.exists():
        return final
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix=".pending-", dir=out))
    model.save_pretrained(tmp)
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    write(tmp / "state.json", {"identity": identity, "cursor": cursor,
                               "adapter_sha256": digest(tmp / "adapter_model.safetensors"),
                               "optimizer_sha256": digest(tmp / "optimizer.pt")})
    tmp.rename(final)
    return final


def main():
    parser = argparse.ArgumentParser(__doc__)
    configure(parser)
    parser.add_argument("--mode", choices=["inventory", "qualify", "train"], default="qualify")
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--wait-for-dataset", type=Path, help="Content-addressed dataset installation marker")
    parser.add_argument("--dataset-sha256", help="Expected archive digest in the installation marker")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-pixels", type=int, default=1048576)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=11282026)
    parser.add_argument("--save-steps", type=int, default=64)
    parser.add_argument("--max-seconds", type=float, help="Paid wall-time available from process start, excluding reserved evaluation time")
    args = parser.parse_args()
    if args.mode == "train" and (not args.max_seconds or args.max_seconds <= 0):
        parser.error("--mode train requires a positive --max-seconds")
    started = time.monotonic()
    torch.manual_seed(args.seed)
    system = verified_system(args.system)
    if args.mode == "inventory":
        data = samples(args.dataset)
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
        setup_processor(processor, args.max_pixels)
        stats = inventory(processor, data, args, system)
        print(json.dumps({k:v for k,v in stats.items() if k not in ("rows","config")}, indent=2))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    model, processor, receipt = load_gen3(args)
    setup_processor(processor, args.max_pixels)
    write(args.out / "parent.json", receipt)
    if args.wait_for_dataset:
        if not args.dataset_sha256:
            raise ValueError("The staging marker requires a matching dataset digest")
        print("Generation-3 parent verified. Waiting for the frozen training archive.", flush=True)
        while not args.wait_for_dataset.is_file():
            if time.monotonic() - started > 20 * 60:
                raise TimeoutError("Training archive did not arrive during the qualification window")
            time.sleep(4)
        if args.wait_for_dataset.read_text().strip() != args.dataset_sha256:
            raise ValueError("Dataset installation digest differs from the qualified plan")
    data = samples(args.dataset)
    stats = inventory(processor, data, args, system)
    model, targets = lora_model(model, args.rank)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    timing = qualify(model, processor, data, stats, system, args, optimizer)
    timing.update(initialization_and_probe_seconds=time.monotonic()-started, rows=len(data), targets=targets)
    write(args.out / "qualification.json", timing)
    if args.mode == "qualify":
        return
    order = list(range(len(data)))
    random.Random(args.seed).shuffle(order)
    identity = dict(parent=receipt, inventory=digest(args.inventory), rank=args.rank, lr=args.lr, accum=args.accum,
                    seed=args.seed, targets=targets, implementation=digest(Path(__file__)))
    prior = sorted(args.out.glob("checkpoint-*/state.json"))
    cursor = 0
    if prior:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        latest = prior[-1]
        state = json.loads(latest.read_bytes())
        adapter = latest.parent / "adapter_model.safetensors"
        optfile = latest.parent / "optimizer.pt"
        if state["identity"] != identity or digest(adapter) != state["adapter_sha256"] or digest(optfile) != state["optimizer_sha256"]:
            raise ValueError("Saved checkpoint does not match requested training job")
        set_peft_model_state_dict(model, load_file(str(adapter)))
        optimizer.load_state_dict(torch.load(optfile, weights_only=True, map_location="cpu"))
        cursor = state["cursor"]
    deadline = started + args.max_seconds
    if deadline - time.monotonic() < timing["conservative_epoch_seconds"] * (len(data)-cursor) / len(data) + 90:
        raise SystemExit("Measured full epoch exceeds the allocated wall time. No new persistent optimizer step taken.")
    while cursor < len(data):
        group = order[cursor:cursor + args.accum]
        losses = [backward(model, processor, data[i], system, args, len(group)) for i in group]
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        cursor += len(group)
        near_deadline = time.monotonic() + 90 >= deadline
        if cursor == len(data) or math.ceil(cursor/args.accum) % args.save_steps == 0 or near_deadline:
            save_checkpoint(model, optimizer, args.out, cursor, identity)
        print(json.dumps(dict(completed_rows=cursor, total_rows=len(data), loss=sum(losses)/len(losses),
                              grad_norm=float(norm), seconds=time.monotonic()-started)), flush=True)
        if near_deadline and cursor < len(data):
            raise SystemExit("Stopped at a verified partial checkpoint before the paid wall-time ceiling")
    write(args.out / "complete.json", dict(rows=cursor, inventory_sha256=identity["inventory"],
                                           elapsed_seconds=time.monotonic()-started))


if __name__ == "__main__":
    main()
