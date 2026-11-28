"""Inference on original prompts with model-produced, broker-observed tool histories."""
import json
from pathlib import Path

from atlantic_gen3 import digest, load_gen3
from target_data import generate_public
from train_targeted import setup_processor


def load_inference(args, adapter_path=None, max_pixels=1048576):
    model, processor, parent = load_gen3(args)
    setup_processor(processor, max_pixels)
    if adapter_path is not None:
        from peft import PeftModel
        adapter_path = Path(adapter_path)
        state = json.loads((adapter_path / "state.json").read_bytes())
        if state["identity"]["parent"] != parent or state["adapter_sha256"] != digest(adapter_path / "adapter_model.safetensors"):
            raise ValueError("Private SFT adapter or generation-3 lineage mismatch")
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    return model.eval(), processor, parent


def generate_next(model, processor, item, system, image_root, *, observed_history=None, max_new_tokens=512):
    """Accept only the question, image and the actual prior broker exchanges on this run."""
    allowed = {"id", "image_path", "image_sha256"}
    row = {key: item[key] for key in allowed if key in item}
    history = [{"role": "user", "content": item["prompt"]}, *(observed_history or [])]
    if history[-1]["role"] not in {"user", "tool"}:
        raise ValueError("Generation history must end at the question or a broker observation")
    # generate_public removes the last assistant entry before encoding. No gold response is required.
    row["messages"] = [*history, {"role": "assistant", "content": "placeholder"}]
    if item.get("evaluation_mode") in {"tool", "tool_loop_replay"} or item.get("provider_mode"):
        row["provider_mode"] = "evaluation"
    return generate_public(model, processor, row, system, image_root, max_new_tokens)
