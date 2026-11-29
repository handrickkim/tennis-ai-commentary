"""Pinned 4B NF4 inference only; all outputs stay in this independent run directory."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

RUN = Path(__file__).resolve().parent
PROJECT = Path((_WS + "/LLM/Tennis_VLM_Final"))

def write_new(name, value):
    with (RUN / name).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, help="Optional directory containing the original test clips")
    args = parser.parse_args()
    if (RUN / "inference-report.json").exists():
        raise FileExistsError("This experiment already has a report; use a new run directory")
    download = json.loads((RUN / "download-report.json").read_text())
    report = {
        "status": "running", "model_id": download["model_id"], "revision": download["revision"],
        "mode": "real_video_8_frames" if args.videos else "synthetic_single_image",
        "quantization": "NF4 double quantization; visual and lm_head excluded",
        "dtype": "bfloat16", "attention": "sdpa", "seed": 42, "results": [],
        "real_video_inference_executed": False,
    }
    monitor = None
    monitor_stream = None
    monitor_errors = None
    torch = None
    started = time.perf_counter()
    try:
        other_compute = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True
        ).strip()
        if other_compute:
            raise RuntimeError("GPU compute is already in use; no model was loaded: " + other_compute)
        report["gpu_before"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
             "--format=csv,noheader,nounits"], text=True
        ).strip()
        monitor_stream = (RUN / "gpu-samples.csv").open("x")
        monitor_errors = (RUN / "gpu-monitor.stderr.log").open("x")
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits", "--loop-ms=200"],
            stdout=monitor_stream, stderr=monitor_errors,
        )
        import torch
        import bitsandbytes as bnb
        from PIL import Image, ImageDraw
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        sys.path.insert(0, str(PROJECT))
        import forehand_vlm as core
        report["reused_functions"] = ["forehand_vlm.generate", "forehand_vlm.encode_video (video mode only)",
                                      "forehand_vlm.load_split (video mode only)"]
        report["packages"] = {name: importlib.metadata.version(name) for name in
                              ("torch", "torchvision", "transformers", "accelerate", "bitsandbytes", "peft", "opencv-python")}
        torch.set_num_threads(2)
        assert torch.cuda.is_available(), "CUDA unavailable"
        assert torch.cuda.is_bf16_supported(including_emulation=False), "Native BF16 unavailable"
        torch.cuda.set_device(0)
        torch.manual_seed(42)
        free, total = torch.cuda.mem_get_info()
        if free < 8 * 1024**3:
            raise RuntimeError("Less than 8 GiB free; model loading skipped")
        report["device"] = {"name": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
                            "native_bf16": True, "free_before_load_bytes": free, "total_bytes": total}
        torch.cuda.reset_peak_memory_stats()

        def memory():
            torch.cuda.synchronize()
            free, total = torch.cuda.mem_get_info()
            return {
                "allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved(),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "device_free_bytes": free, "device_total_bytes": total,
            }

        load_start = time.perf_counter()
        processor = AutoProcessor.from_pretrained(
            report["model_id"], revision=report["revision"], local_files_only=True,
            cache_dir=download["snapshot_path"].split("/models--", 1)[0], trust_remote_code=False,
        )
        config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["model.visual", "lm_head"],
        )
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            report["model_id"], revision=report["revision"], local_files_only=True,
            cache_dir=download["snapshot_path"].split("/models--", 1)[0],
            quantization_config=config, dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="sdpa", trust_remote_code=False,
        )
        model.eval()
        model.config.text_config.use_cache = True
        torch.cuda.synchronize()
        report["load_seconds"] = time.perf_counter() - load_start
        report["after_load"] = memory()
        quantized_names = [name for name, module in model.named_modules() if isinstance(module, bnb.nn.Linear4bit)]
        report["loaded_in_4bit"] = bool(getattr(model, "is_loaded_in_4bit", False))
        report["linear4bit_count"] = len(quantized_names)
        report["quantized_visual_count"] = sum("visual" in name for name in quantized_names)
        quantized_modules = [module for module in model.modules() if isinstance(module, bnb.nn.Linear4bit)]
        report["quantization_actual"] = {
            "quant_types": sorted({str(module.weight.quant_type) for module in quantized_modules}),
            "compute_dtypes": sorted({str(module.compute_dtype) for module in quantized_modules}),
            "double_quant_enabled": all(module.weight.compress_statistics for module in quantized_modules),
            "visual_parameter_dtypes": sorted({str(p.dtype) for p in model.model.visual.parameters()}),
        }
        report["device_map"] = getattr(model, "hf_device_map", None)
        report["parameter_devices"] = sorted({str(p.device) for p in model.parameters()})
        assert report["parameter_devices"] == ["cuda:0"], "Unexpected parameter placement"
        report["attention_actual"] = getattr(model.config.text_config, "_attn_implementation", None)
        assert report["loaded_in_4bit"] and quantized_names, "4-bit loading was not applied"
        assert not report["quantized_visual_count"], "Visual tower was unexpectedly quantized"
        if args.videos:
            records = core.load_split(PROJECT / "sft_data", "test", args.videos)
            cases = [(p.name, (p, prompt, answer)) for p, prompt, answer in records]
            cap = 320
        else:
            image = Image.new("RGB", (320, 192), "white")
            draw = ImageDraw.Draw(image)
            draw.rectangle((32, 48, 128, 144), fill="red")
            draw.ellipse((192, 48, 288, 144), fill="blue")
            image.save(RUN / "synthetic-input.png")
            cases = [("synthetic-input.png", image)]
            cap = 128
            report["synthetic_input_description"] = "White background, red square on the left, blue circle on the right"
            report["video_skip_reason"] = "No original tennis MP4 files were found in user directories"
        report["max_new_tokens"] = cap
        for name, item in cases:
            prep_start = time.perf_counter()
            if args.videos:
                batch, media = core.encode_video(processor, item, 8, 320)
            else:
                prompt = "이미지에서 보이는 색상과 도형을 한국어로 한두 문장으로 설명하세요. 실제 테니스 장면을 추측하지 마세요."
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                batch = dict(processor(text=[text], images=[item], do_resize=False, return_tensors="pt"))
                media = {"width": 320, "height": 192, "prompt": prompt,
                         "image_grid_thw": batch["image_grid_thw"].tolist(),
                         "input_sha256": hashlib.sha256((RUN / name).read_bytes()).hexdigest()}
            batch = {key: value.to("cuda:0") for key, value in batch.items()}
            torch.cuda.synchronize()
            prep_seconds = time.perf_counter() - prep_start
            inference_start = time.perf_counter()
            answer, stats = core.generate(model, processor, batch, cap, with_stats=True)
            torch.cuda.synchronize()
            inference_seconds = time.perf_counter() - inference_start
            if not answer.strip():
                raise RuntimeError("The model generated an empty answer")
            report["results"].append({
                "input": name, "media": media, "input_tokens": batch["input_ids"].shape[-1],
                "preprocess_and_transfer_seconds": prep_seconds, "generation_seconds": inference_seconds,
                "tokens_per_second": stats["generated_tokens"] / inference_seconds,
                "generation": stats, "answer": answer, "memory": memory(),
            })
            print(json.dumps(report["results"][-1], ensure_ascii=False), flush=True)
            if args.videos:
                report["real_video_inference_executed"] = True
            del batch
        report["final_memory"] = memory()
        report["status"] = "completed"
    except Exception as error:
        report["status"] = "oom" if torch is not None and isinstance(error, torch.cuda.OutOfMemoryError) else "failed"
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
        report["automatic_retries"] = 0
        print(report["traceback"], file=sys.stderr, flush=True)
    finally:
        if monitor is not None:
            monitor.terminate()  # Stop only the nvidia-smi monitor created by this script.
            monitor.wait(timeout=10)
        if monitor_stream is not None:
            monitor_stream.close()
        if monitor_errors is not None:
            monitor_errors.close()
        samples = []
        sample_path = RUN / "gpu-samples.csv"
        if sample_path.exists():
            for row in csv.reader(sample_path.read_text().splitlines()):
                try:
                    samples.append({"timestamp": row[0].strip(), "used_mib": int(row[2].strip()),
                                    "free_mib": int(row[3].strip()), "util_percent": int(row[4].strip())})
                except (ValueError, IndexError):
                    pass
        if samples:
            report["nvidia_smi_sampled_peak_used_mib"] = max(s["used_mib"] for s in samples)
            report["nvidia_smi_sampled_min_free_mib"] = min(s["free_mib"] for s in samples)
            report["nvidia_smi_sample_count"] = len(samples)
            report["nvidia_smi_sampling_interval_ms"] = 200
        report["elapsed_seconds"] = time.perf_counter() - started
        report["measurement_note"] = "Single cold run; device sampling includes display and CUDA context; image results do not validate 8-frame video or QLoRA training."
        write_new("inference-report.json", report)
    return 0 if report["status"] == "completed" else 1

if __name__ == "__main__":
    raise SystemExit(main())

