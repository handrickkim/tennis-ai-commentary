import argparse
from contextlib import nullcontext
import hashlib
from pathlib import Path
import json
import random

from peft import PeftModel
import torch

from forehand_vlm import (
    MODEL_ID, REVISION, ROOT, add_media_args, cuda_device, encode_video,
    generate, load_base, load_processor, load_split, write_json,
)


def main():
    parser = argparse.ArgumentParser(description="Paired video generation with the frozen base and the selected adapter")
    add_media_args(parser)
    parser.add_argument("--adapter", type=Path, default=ROOT / "adapter/full")
    parser.add_argument("--training-report", type=Path, default=ROOT / "results/full_training.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--split", choices=("test", "val"), required=True)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--prompt-file", type=Path, help="Replace only the user instruction for a separate experiment")
    args = parser.parse_args()
    report = json.loads(args.training_report.read_text(encoding="utf-8"))
    if report["mode"] != "full" or report["status"] != "completed" or report["model_revision"] != REVISION:
        raise ValueError("A completed full-training run with the matching base revision is required")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    prompt = None
    if args.prompt_file is not None:
        prompt = args.prompt_file.read_text(encoding="utf-8-sig").strip()
        if not prompt or "<video>" in prompt:
            parser.error("The prompt file must contain text without a video placeholder")
        if any(args.output.resolve().is_relative_to((ROOT / protected).resolve())
               for protected in ("results", "adapter", "data", "sft_data")):
            parser.error("Provide a separate --output directory for prompt experiments")
        if any((args.output / f"{args.split}_{name}.json").exists()
               for name in ("generations", "blind_review", "blind_key")):
            parser.error("This prompt experiment output already exists")
    rows = load_split(args.data, args.split, args.videos)
    filenames = {path.name for path, _, _ in rows}
    if filenames.intersection(report["training_videos"]) or (
        args.split == "test" and filenames.intersection(report["validation_videos"])
    ):
        raise ValueError("Evaluation data overlap with training or checkpoint selection data")

    adapter_digest = hashlib.sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    recorded_digest = report.get("adapter_sha256")
    if recorded_digest is not None and adapter_digest != recorded_digest:
        raise ValueError("The adapter does not match the selected checkpoint in the training report")
    device = cuda_device()
    processor = load_processor(args.offline)
    model = PeftModel.from_pretrained(load_base(args.offline, training=False), args.adapter)
    model.eval()
    rng = random.Random(report["seed"])
    pairs, blind, key = [], [], []
    for index, row in enumerate(rows, 1):
        if prompt is not None:
            row = (row[0], prompt, row[2])
        batch, media = encode_video(processor, row, report["frames"], report["max_side"])
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs, generation_stats = {}, {}
        for variant, context in (("base", model.disable_adapter()), ("lora", nullcontext())):
            with context:
                text, stats = generate(model, processor, batch, args.max_new_tokens, with_stats=True)
            outputs[variant] = text
            generation_stats[variant] = stats
            print(f"{row[0].name} {variant}: {stats['generated_tokens']} tokens, {stats['finish_reason']}", flush=True)
        pairs.append({"video": row[0].name, "media": media, "reference": row[-1],
                      **outputs, "generation_stats": generation_stats})
        order = list(outputs)
        rng.shuffle(order)
        for letter, variant in zip("AB", order):
            item_id = f"{index:02d}-{letter}"
            blind.append({"id": item_id, "video": row[0].name, "response": outputs[variant],
                          "reference": row[-1]})
            key.append({"id": item_id, "model": variant})
    metadata = {
        "model": MODEL_ID, "revision": REVISION, "split": args.split, "adapter": args.adapter.name,
        "adapter_sha256": adapter_digest,
        "best_epoch": report["best_epoch"], "max_new_tokens": args.max_new_tokens,
        "do_sample": False, "frames": report["frames"], "max_side": report["max_side"],
        "quantization": report["quantization"], "seed": report["seed"],
        "sampling": "greedy", "attention_implementation": report["attention_implementation"],
        "gpu": torch.cuda.get_device_name(device), "cuda": torch.version.cuda,
        "compute_dtype": "bfloat16" if torch.cuda.is_bf16_supported() else "float16",
        "comparison": "The same 4-bit base, prompt, and preprocessed video tensors are used with the adapter disabled and enabled.",
    }
    if prompt is not None:
        metadata["experiment"] = "Exploratory prompt comparison on previously analyzed clips"
        metadata["prompt_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    write_json(args.output / f"{args.split}_generations.json", {"settings": metadata, "pairs": pairs})
    write_json(args.output / f"{args.split}_blind_review.json", blind)
    write_json(args.output / f"{args.split}_blind_key.json", key)


if __name__ == "__main__":
    main()
