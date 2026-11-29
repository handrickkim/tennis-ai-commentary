"""Exploratory 4B base-only video inference; original project files are read-only."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
PROJECT = Path((_WS + "/LLM/Tennis_VLM_Final"))

def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--condition", required=True, choices=("f8_s448","f16_s320","f16_s448"))
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT) or out == ROOT:
        raise ValueError("Output must be a new subdirectory of this experiment")
    out.mkdir(exist_ok=False)
    pre = json.loads((ROOT / "preflight.json").read_text())
    pre.update(pre["conditions"][args.condition])
    prompt = (ROOT / "prompt.txt").read_text(encoding="utf-8").strip()
    assert hashlib.sha256(prompt.encode()).hexdigest() == pre["prompt_sha256"]
    metadata = {row["video"]: row for row in pre["videos"]}
    if any(name not in metadata for name in args.clips):
        raise ValueError("Unverified input clip")
    result = {"status": "running", "settings": {
        "model": pre["model_id"], "revision": pre["revision"], "split": "test",
        "adapter": None, "variants_executed": ["base"], "condition": args.condition, "frames": pre["frames"], "max_side": pre["max_side"],
        "max_new_tokens": pre["max_new_tokens"], "do_sample": False, "sampling": "greedy",
        "quantization": "NF4 double quantization; vision BF16; no LoRA",
        "compute_dtype": "bfloat16", "attention_implementation": "sdpa", "seed": 42,
        "prompt_sha256": pre["prompt_sha256"], "experiment": pre["experiment"],
        "comparison_note": pre["comparison_note"],
        "reused_functions": ["forehand_vlm.load_split", "forehand_vlm.sample_video",
                             "forehand_vlm.encode_video", "forehand_vlm.generate"],
    }, "pairs": [], "errors": []}
    torch = None
    monitor = None
    monitor_file = None
    monitor_error = None
    current_clip = None
    started = time.perf_counter()
    sample_path = out / "gpu-samples.csv"
    try:
        other = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True
        ).strip()
        if other:
            raise RuntimeError("GPU compute already in use; skipped: " + other)
        monitor_file = sample_path.open("x")
        monitor_error = (out / "gpu-monitor.stderr.log").open("x")
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits", "--loop-ms=200"],
            stdout=monitor_file, stderr=monitor_error,
        )
        import torch
        import bitsandbytes as bnb
        from PIL import Image, ImageDraw
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        sys.path.insert(0, str(PROJECT))
        import forehand_vlm as core
        from experiments.forehand_five_stage.check_format import HEADINGS, inspect
        torch.set_num_threads(2)
        torch.manual_seed(42)
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        torch.cuda.set_device(0)
        if torch.cuda.mem_get_info()[0] < 8 * 1024**3:
            raise RuntimeError("Insufficient free VRAM before model load")
        result["settings"].update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
        result["packages"] = {name: importlib.metadata.version(name) for name in
                              ("torch", "torchvision", "transformers", "peft", "bitsandbytes", "accelerate", "opencv-python")}
        torch.cuda.reset_peak_memory_stats()

        def memory():
            torch.cuda.synchronize()
            free, total = torch.cuda.mem_get_info()
            return {"allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved(),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "device_free_bytes": free, "device_total_bytes": total}

        load_start = time.perf_counter()
        processor = AutoProcessor.from_pretrained(
            pre["model_id"], revision=pre["revision"], cache_dir=pre["cache_dir"],
            local_files_only=True, trust_remote_code=False,
        )
        config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["model.visual", "lm_head"],
        )
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            pre["model_id"], revision=pre["revision"], cache_dir=pre["cache_dir"],
            local_files_only=True, trust_remote_code=False, quantization_config=config,
            dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
        )
        model.eval()
        model.config.text_config.use_cache = True
        torch.cuda.synchronize()
        result["load_seconds"] = time.perf_counter() - load_start
        result["load_memory"] = memory()
        qnames = [name for name, module in model.named_modules() if isinstance(module, bnb.nn.Linear4bit)]
        assert qnames and not any("visual" in name for name in qnames)
        assert {str(p.device) for p in model.parameters()} == {"cuda:0"}
        assert {p.dtype for p in model.model.visual.parameters()} == {torch.bfloat16}
        result["actual_model"] = {"linear4bit_count": len(qnames), "quantized_visual_count": 0,
                                  "parameter_devices": ["cuda:0"], "visual_dtype": "torch.bfloat16",
                                  "attention": model.config.text_config._attn_implementation}
        records = {p.name: (p, prompt, answer) for p, _, answer in
                   core.load_split(PROJECT / "sft_data", "test", PROJECT / "videos")}
        labels = json.loads((PROJECT / "data/forehand_labels_20.json").read_text(encoding="utf-8-sig"))["labels"]
        visibility = {row["video"]: row["impact_visibility"] for row in labels}
        expected = HEADINGS.findall(prompt)
        assert len(expected) == 5
        for name in args.clips:
            current_clip = name
            torch.cuda.reset_peak_memory_stats()
            sample_offset = sample_path.stat().st_size
            before = memory()
            prep_start = time.perf_counter()
            record = records[name]
            batch, media = core.encode_video(processor, record, pre["frames"], pre["max_side"])
            previous = next(row for row in pre["preprocessing"] if row["video"] == name)
            assert media["source_indices"] == previous["source_indices"]
            assert media["sampled_rgb_sha256"] == previous["sampled_rgb_sha256"]
            assert media["video_tokens"] == pre["expected_video_tokens"], "Unexpected video token budget"
            batch = {key: value.to("cuda:0") for key, value in batch.items()}
            torch.cuda.synchronize()
            prep_seconds = time.perf_counter() - prep_start

            generation_start = time.perf_counter()
            answer, stats = core.generate(model, processor, batch, pre["max_new_tokens"], with_stats=True)
            torch.cuda.synchronize()
            generation_seconds = time.perf_counter() - generation_start
            if not answer.strip():
                raise RuntimeError("Empty model response")
            measured_memory = memory()
            with sample_path.open("rb") as stream:
                stream.seek(sample_offset)
                lines = stream.read().decode().splitlines()
            samples = []
            for row in csv.reader(lines):
                try:
                    samples.append({"used_mib": int(row[2].strip()), "free_mib": int(row[3].strip())})
                except (ValueError, IndexError):
                    pass
            measure = {"preprocess_and_transfer_seconds": prep_seconds, "generation_seconds": generation_seconds,
                       "tokens_per_second": stats["generated_tokens"] / generation_seconds,
                       "before_preprocessing": before, **measured_memory,
                       "nvidia_smi_sampled_peak_used_mib": max((s["used_mib"] for s in samples), default=None),
                       "nvidia_smi_sampled_min_free_mib": min((s["free_mib"] for s in samples), default=None),
                       "nvidia_smi_sample_count": len(samples), "sampling_interval_ms": 200}

            # Re-decode with the unchanged sampler and verify these saved PNGs represent the actual input.
            pixels, _, raw_info = core.sample_video(record[0], pre["frames"], pre["max_side"])
            assert raw_info["sampled_rgb_sha256"] == media["sampled_rgb_sha256"]
            frame_dir = out / "input_frames" / record[0].stem
            frame_dir.mkdir(parents=True, exist_ok=False)
            frame_paths = []
            sheet = Image.new("RGB", (2 * media["width"], ((pre["frames"] + 1) // 2) * (media["height"] + 24)), "white")
            draw = ImageDraw.Draw(sheet)
            for pos, (index, frame) in enumerate(zip(media["source_indices"], pixels)):
                image = Image.fromarray(frame.permute(1,2,0).numpy())
                image_path = frame_dir / f"frame-{index:06d}.png"
                image.save(image_path)
                frame_paths.append(str(image_path.relative_to(ROOT)))
                x, y = (pos % 2) * media["width"], (pos // 2) * (media["height"] + 24)
                sheet.paste(image, (x, y + 24))
                draw.text((x + 4, y + 4), f"frame {index} | {index/media['source_fps']:.3f}s", fill="black")
            sheet.save(frame_dir / "contact-sheet.png")
            media.update(
                source_times_seconds=[i/media["source_fps"] for i in media["source_indices"]],
                input_frame_files=frame_paths, contact_sheet=str((frame_dir/"contact-sheet.png").relative_to(ROOT)),
                same_frame_indices_as_4b_baseline=previous["same_frame_indices_as_4b_baseline"],
            )
            pair = {"video": name, "media": media, "reference": record[2], "base": answer,
                    "input_tokens": int(batch["input_ids"].shape[-1]),
                    "generation_stats": {"base": stats}, "measurements": {"base": measure},
                    "format_checks": {"base": inspect(answer, expected, visibility[name])}}
            result["pairs"].append(pair)
            write_new(out / (record[0].stem + ".json"), pair)
            with (out / (record[0].stem + ".txt")).open("x", encoding="utf-8") as stream:
                stream.write(answer + "\n")
            print(json.dumps({"video": name, "stats": stats, "measurement": measure,
                              "headings_complete": pair["format_checks"]["base"]["all_headings_in_order_once"]},
                             ensure_ascii=False), flush=True)
            del batch, pixels
        result["status"] = "completed"
    except Exception as error:
        result["status"] = "oom" if torch is not None and isinstance(error, torch.cuda.OutOfMemoryError) else "failed"
        result["errors"].append({"video": current_clip, "type": type(error).__name__,
                                 "message": str(error), "traceback": traceback.format_exc()})
        result["automatic_retries"] = 0
        print(traceback.format_exc(), file=sys.stderr, flush=True)
    finally:
        if monitor is not None:
            monitor.terminate()  # Only the monitor created by this process.
            monitor.wait(timeout=10)
        if monitor_file is not None:
            monitor_file.close()
        if monitor_error is not None:
            monitor_error.close()
        result["elapsed_seconds"] = time.perf_counter() - started
        result["measurement_note"] = "Per-clip PyTorch peaks reset before preprocessing; sampled device values include display/context and may miss sub-200ms peaks. Separate phases use separate model loads."
        write_new(out / "test_generations.json", result)
    return 0 if result["status"] == "completed" else 1

if __name__ == "__main__":
    raise SystemExit(main())

