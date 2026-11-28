"""Read a text prompt or image using the release's public-answer boundary."""
import argparse
from pathlib import Path

from atlantic_gen3 import HERE, digest, load_gen3, verified_system

ADAPTER_SHA256 = "65743124a971ba9614719d9e6248c231f4c5da27f4842f0bf5a81accd60b7beb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Downloaded Atlantic v0.9 snapshot")
    parser.add_argument("--exact-base", type=Path, help="Original pinned Qwen snapshot for unmerged adapter inference")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    from inference_targeted import generate_next
    from train_targeted import setup_processor

    args.system = HERE / "system.txt"
    system = verified_system(args.system)
    if args.exact_base:
        from peft import PeftModel
        args.base = args.exact_base
        adapter = args.weights / "exact/adapter"
        if digest(adapter / "adapter_model.safetensors") != ADAPTER_SHA256:
            raise ValueError("The SFT adapter differs from the evaluated checkpoint")
        model, processor, _ = load_gen3(args)
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    else:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        model = AutoModelForImageTextToText.from_pretrained(
            args.weights, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda"},
            attn_implementation="sdpa")
        processor = AutoProcessor.from_pretrained(args.weights, local_files_only=True)
    setup_processor(processor, 1048576)
    item = {"id": "interactive", "prompt": args.prompt}
    image_root = Path.cwd()
    if args.image:
        image = args.image.resolve(strict=True)
        image_root = image.parent
        item.update(image_path=image.name, image_sha256=digest(image))
    result = generate_next(model.eval(), processor, item, system, image_root,
                           max_new_tokens=args.max_new_tokens)
    if not result["complete"]:
        raise SystemExit("No complete public answer was returned within this generation allowance.")
    print(result["public"])


if __name__ == "__main__":
    main()
