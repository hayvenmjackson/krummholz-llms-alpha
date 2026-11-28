import hashlib
import io
import json
from copy import deepcopy
from functools import cache
from pathlib import Path

import torch
from PIL import Image


@cache
def tool_contract():
    raw = Path(__file__).with_name("readonly-v2-prompt.txt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "50ad94fdaf7649f6ce9b9ce501877c8cf0fe6d0fc277caea1f34b6af76a64616":
        raise ValueError("Read-only v2 training contract hash mismatch")
    return raw.decode("utf8")


def conversation(row, system, image_root):
    if row.get("messages"):
        messages = deepcopy(row["messages"])
        if messages[0]["role"] == "system":
            if messages[0]["content"] != system:
                raise ValueError(f"{row['id']} has a conflicting system prompt")
            messages = messages[1:]
        if row.get("provider_mode") or any(msg["role"] == "tool" for msg in messages):
            system = system + "\n\n" + tool_contract()
    else:
        messages = [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["answer"]}]
    for msg in messages:
        if msg["role"] not in {"user", "assistant", "tool"} or not isinstance(msg.get("content", ""), str):
            raise ValueError(f"Unexpected message on {row['id']}")
        serialized = json.dumps(msg, ensure_ascii=False)
        if any(tag in serialized for tag in ("<|", "<think>", "</think>")) or msg.get("reasoning_content"):
            raise ValueError(f"Reserved chat tokens or private reasoning in {row['id']}")
    if messages[0]["role"] != "user" or messages[-1]["role"] != "assistant" or not all(
        msg.get("content") or msg.get("tool_calls") for msg in messages
    ):
        raise ValueError(f"Invalid conversation in {row['id']}")
    image = None
    if row.get("image_path"):
        path = (image_root / row["image_path"]).resolve()
        if not path.is_relative_to(image_root.resolve()):
            raise ValueError("image path escaped the image directory")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Image hash mismatch in {row['id']}")
        with Image.open(io.BytesIO(raw)) as opened:
            image = opened.convert("RGB")
        messages[0]["content"] = [{"type": "image"}, {"type": "text", "text": messages[0]["content"]}]
    return [{"role": "system", "content": system}, *messages], image


def _tokens(processor, row, messages, image, *, generating):
    formatted = processor.tokenizer.apply_chat_template(messages, tools=row.get("tools"), tokenize=False,
        add_generation_prompt=generating, enable_thinking=True, preserve_thinking=True)
    kwargs = {"images": [image]} if image is not None else {}
    features = processor(text=[formatted], return_tensors="pt", add_special_tokens=False, **kwargs)
    if bool("pixel_values" in features) != bool(image is not None):
        raise ValueError(f"Processor image mismatch in {row['id']}")
    return features


def answer_labels(ids, tokenizer, expected_turns):
    """Mask prompts, observations and empty native thinking blocks. Train public outputs and the end marker."""
    special = tokenizer.convert_tokens_to_ids
    start, end, think_end = (special(x) for x in ("<|im_start|>", "<|im_end|>", "</think>"))
    marker = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    labels = torch.full_like(ids, -100)
    tokens = ids[0].tolist()
    turns = 0
    for i, token in enumerate(tokens):
        if token != start or tokens[i:i + len(marker)] != marker:
            continue
        end_pos = tokens.index(end, i + len(marker))
        left = tokens.index(think_end, i + len(marker), end_pos) + 1
        if left >= end_pos or not tokenizer.decode(tokens[left:end_pos]).strip():
            raise ValueError("No visible assistant target")
        labels[0, left:end_pos + 1] = ids[0, left:end_pos + 1]
        turns += 1
    if turns != expected_turns or turns == 0:
        raise ValueError("Encoded conversation changed its assistant boundaries")
    return labels


def encode_row(processor, row, system, image_root, max_length):
    messages, image = conversation(row, system, Path(image_root))
    features = _tokens(processor, row, messages, image, generating=False)
    ids = features["input_ids"]
    if ids.shape[1] > max_length:
        raise ValueError(f"{row['id']} needs {ids.shape[1]} tokens, exceeds {max_length}; no truncation applied")
    labels = answer_labels(ids, processor.tokenizer, sum(m["role"] == "assistant" for m in messages))
    features["labels"] = labels
    return features


@torch.inference_mode()
def generate_public(model, processor, row, system, image_root, max_new_tokens=512):
    """Evaluate the final reply with the supplied history. Tool-loop evaluation must separately execute each call."""
    messages, image = conversation(row, system, Path(image_root))
    inputs = _tokens(processor, row, messages[:-1], image, generating=True).to(model.device)
    stop = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    output = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, eos_token_id=stop,
                            pad_token_id=processor.tokenizer.pad_token_id, use_cache=True)
    ids = output[0, inputs["input_ids"].shape[1]:].tolist()
    close = processor.tokenizer.convert_tokens_to_ids("</think>")
    public = ""
    if close in ids and stop in ids and ids.index(close) < ids.index(stop):
        public = processor.tokenizer.decode(ids[ids.index(close) + 1:ids.index(stop)], skip_special_tokens=True).strip()
    return dict(id=row["id"], public=public, complete=bool(public), generated_tokens=len(ids))
