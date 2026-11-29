import argparse
from contextlib import nullcontext
import gc
import hashlib
from importlib.metadata import version
import math
import platform
import random
from pathlib import Path
import time

from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
import torch

from forehand_vlm import (
    MODEL_ID, REVISION, ROOT, add_media_args, cuda_device, encode_video, generate,
    load_base, load_processor, load_split, write_json,
)

TARGET_MODULES = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)"


def mean_loss(losses):
    weighted_total = sum(loss * tokens for loss, tokens in losses)
    return weighted_total / sum(tokens for _, tokens in losses)


def main():
    parser = argparse.ArgumentParser(description="Qwen3-VL video QLoRA")
    add_media_args(parser)
    parser.add_argument("--smoke", action="store_true", help="One epoch on two training clips, followed by reload")
    parser.add_argument("--adapter-dir", type=Path, default=ROOT / "adapter")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--max-side", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--accumulation", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.frames < 2 or args.frames % 2 or args.max_side < 64 or args.max_side % 32:
        parser.error("Use an even frame count and a maximum side divisible by 32")
    if min(args.epochs, args.accumulation) < 1 or args.learning_rate <= 0:
        parser.error("Epochs, accumulation and learning rate must be positive")

    run = "smoke" if args.smoke else "full"
    run_file = args.results / f"{run}_training.json"
    adapter_dir = args.adapter_dir / run
    if (adapter_dir / "adapter_config.json").exists():
        raise FileExistsError(f"Specify a new --adapter-dir to run another experiment: {adapter_dir}")
    if run_file.exists():
        raise FileExistsError(f"Specify a new --results directory to preserve the training report: {run_file}")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = cuda_device()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)
    train = load_split(args.data, "train", args.videos)
    validation = load_split(args.data, "val", args.videos)
    if args.smoke:
        train = [train[0], train[3]]
    epochs = 1 if args.smoke else args.epochs
    accumulation = 1 if args.smoke else args.accumulation
    report = {
        "status": "running", "mode": run, "model": MODEL_ID, "model_revision": REVISION,
        "platform": platform.platform(), "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "transformers", "accelerate", "peft", "bitsandbytes", "opencv-python")},
        "gpu": torch.cuda.get_device_name(device), "cuda": torch.version.cuda,
        "free_gpu_bytes_before_load": free_bytes, "total_gpu_bytes": total_bytes,
        "seed": args.seed, "epochs": epochs, "batch_size": 1, "gradient_accumulation": accumulation,
        "frames": args.frames, "max_side": args.max_side, "learning_rate": args.learning_rate,
        "optimizer": "AdamW", "scheduler": "constant", "max_grad_norm": 1.0,
        "quantization": "NF4 double quantization, frozen vision encoder and language model base",
        "compute_dtype": "bfloat16" if torch.cuda.is_bf16_supported() else "float16",
        "attention_implementation": "sdpa", "gradient_checkpointing": "non-reentrant",
        "lora": {"r": 8, "alpha": 16, "dropout": 0.05, "target_modules": TARGET_MODULES},
        "training_videos": [path.name for path, _, _ in train],
        "validation_videos": [path.name for path, _, _ in validation],
        "steps": [], "history": [],
    }
    write_json(run_file, report)
    started = time.perf_counter()
    try:
        processor = load_processor(args.offline)
        train_batches = [encode_video(processor, row, args.frames, args.max_side, supervised=True) for row in train]
        val_batches = [encode_video(processor, row, args.frames, args.max_side, supervised=True) for row in validation]
        report["media"] = {
            key: {record[0].name: batch[1] for record, batch in zip(records, batches)}
            for key, records, batches in (("train", train, train_batches), ("validation", validation, val_batches))
        }
        write_json(run_file, report)
        print(f"CUDA free before model load: {torch.cuda.mem_get_info(device)[0] / 1024**3:.2f} GiB", flush=True)
        model = load_base(args.offline, training=True)
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        # Keep the frozen image tower in the base compute dtype for video encoding.
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model.model.visual.to(dtype=compute_dtype)
        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05,
            bias="none", target_modules=TARGET_MODULES, revision=REVISION,
        ))
        trainable = [param for param in model.parameters() if param.requires_grad]
        report["trainable_parameters"] = sum(param.numel() for param in trainable)
        report["targeted_module_count"] = len(model.targeted_module_names)
        if not trainable:
            raise RuntimeError("No LoRA parameters were attached")
        optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
        amp = compute_dtype == torch.bfloat16

        def loss_on(item):
            batch, info = item
            inputs = {k: v.to(device) for k, v in batch.items()}
            context = torch.autocast("cuda", dtype=compute_dtype) if amp else nullcontext()
            with context:
                loss = model(**inputs).loss
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Model returned a non-finite loss")
            return loss, info["supervised_tokens"]

        @torch.no_grad()
        def validation_loss():
            model.eval()
            return mean_loss([(float(loss), tokens) for loss, tokens in (loss_on(b) for b in val_batches)])

        best = validation_loss()
        report["history"].append({"epoch": 0, "val_loss": best})
        print(f"Epoch 0 · validation loss {best:.6f}", flush=True)
        write_json(run_file, report)
        best = math.inf
        best_epoch = None
        rng = random.Random(args.seed)
        step = 0
        for epoch in range(1, epochs+1):
            model.train()
            order = list(range(len(train_batches)))
            rng.shuffle(order)
            epoch_losses = []
            for offset in range(0, len(order), accumulation):
                group = [train_batches[i] for i in order[offset:offset+accumulation]]
                total_tokens = sum(info["supervised_tokens"] for _, info in group)
                optimizer.zero_grad(set_to_none=True)
                group_losses = []
                for item in group:
                    loss, tokens = loss_on(item)
                    (loss * (tokens / total_tokens)).backward()
                    group_losses.append((float(loss.detach()), tokens))
                norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                report["steps"].append({"step": step, "epoch": epoch, "loss": mean_loss(group_losses), "grad_norm": float(norm)})
                print(f"Step {step} · training loss {report['steps'][-1]['loss']:.6f}", flush=True)
                epoch_losses.extend(group_losses)
            val = validation_loss()
            report["history"].append({"epoch": epoch, "train_loss": mean_loss(epoch_losses), "val_loss": val})
            print(f"Epoch {epoch} · validation loss {val:.6f}", flush=True)
            if val < best:
                best = val
                best_epoch = epoch
                model.save_pretrained(adapter_dir, safe_serialization=True)
            write_json(run_file, report)

        report["best_epoch"] = best_epoch
        report["best_validation_loss"] = best
        report["adapter_sha256"] = hashlib.sha256((adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
        report["peak_allocated_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
        report["peak_reserved_gpu_bytes"] = torch.cuda.max_memory_reserved(device)
        if args.smoke:
            del trainable, optimizer, model, loss, norm
            gc.collect()
            torch.cuda.empty_cache()
            reloaded = PeftModel.from_pretrained(load_base(args.offline, training=False), adapter_dir)
            reloaded.eval()
            batch, _ = encode_video(processor, train[0], args.frames, args.max_side)
            output = generate(reloaded, processor, {k: v.to(device) for k, v in batch.items()}, 64)
            if not output.strip():
                raise RuntimeError("Reloaded smoke adapter produced an empty response")
            report["adapter_reload"] = {"video": train[0][0].name, "output": output}
            print("Saved adapter reloaded and generated a video-conditioned answer", flush=True)
        report["status"] = "completed"
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        write_json(run_file, report)


if __name__ == "__main__":
    main()
