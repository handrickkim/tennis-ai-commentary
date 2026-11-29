"""Validate packages and tiny CUDA operations; never load a model or run training."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import importlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True

result = {"python": sys.version, "executable": sys.executable, "imports": {}, "errors": []}
packages = {
    "torch": "torch", "torchvision": "torchvision", "transformers": "transformers",
    "peft": "peft", "bitsandbytes": "bitsandbytes", "accelerate": "accelerate",
    "opencv-python": "cv2", "numpy": "numpy", "safetensors": "safetensors",
    "Pillow": "PIL", "matplotlib": "matplotlib",
}
for distribution, module in packages.items():
    try:
        importlib.import_module(module)
        result["imports"][distribution] = {"version": metadata.version(distribution), "ok": True}
    except Exception as error:
        result["imports"][distribution] = {"ok": False, "error": repr(error)}
        result["errors"].append(f"{module}: {error!r}")

try:
    import torch
    torch.set_num_threads(1)
    result["cuda"] = {
        "runtime": torch.version.cuda, "built": torch.backends.cuda.is_built(),
        "available": torch.cuda.is_available(), "device_count": torch.cuda.device_count(),
    }
    assert torch.cuda.is_available(), "CUDA is unavailable"
    torch.cuda.set_device(0)
    result["cuda"].update(
        device_name=torch.cuda.get_device_name(0),
        capability=list(torch.cuda.get_device_capability(0)),
        bf16_supported=torch.cuda.is_bf16_supported(),
        bf16_native=torch.cuda.is_bf16_supported(including_emulation=False),
        total_bytes=torch.cuda.get_device_properties(0).total_memory,
    )
    torch.cuda.reset_peak_memory_stats()
    dtype = torch.bfloat16 if result["cuda"]["bf16_native"] else torch.float16
    x = torch.arange(256, dtype=torch.float32, device="cuda").reshape(16,16).to(dtype) / 256
    y = x @ x.T
    assert bool(torch.isfinite(y).all()), "Non-finite result from tiny CUDA matmul"
    torch.cuda.synchronize()
    result["cuda"]["tiny_matmul_ok"] = True
    import bitsandbytes as bnb
    quantized, state = bnb.functional.quantize_4bit(x, quant_type="nf4", compress_statistics=True)
    restored = bnb.functional.dequantize_4bit(quantized, quant_state=state)
    torch.cuda.synchronize()
    assert restored.shape == x.shape and bool(torch.isfinite(restored).all())
    max_error = float((restored.float() - x.float()).abs().max())
    assert max_error < 0.3, f"Unexpected NF4 reconstruction error: {max_error}"
    result["cuda"]["nf4_double_quant_roundtrip_ok"] = True
    result["cuda"]["nf4_max_abs_error"] = max_error
    result["cuda"]["tiny_test_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    result["cuda"]["tiny_test_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    del x, y, quantized, state, restored
    torch.cuda.empty_cache()
except Exception as error:
    result["errors"].append(f"CUDA/NF4: {error!r}")

try:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    from transformers.video_utils import VideoMetadata
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["visual", "lm_head"],
    )
    result["project_apis"] = {"qwen3_vl_class": Qwen3VLForConditionalGeneration.__name__,
                             "video_metadata": VideoMetadata.__name__,
                             "nf4_config_ok": config.load_in_4bit}
    project = Path((_WS + "/LLM/Tennis_VLM_Final"))
    sys.path.insert(0, str(project))
    result["project_imports"] = {}
    for module in ("forehand_vlm", "train", "evaluate", "build_forehand_sft", "score", "plot_loss", "check_contact"):
        importlib.import_module(module)
        result["project_imports"][module] = True
    import cv2
    result["opencv_ffmpeg"] = any("FFMPEG:" in line and "YES" in line for line in cv2.getBuildInformation().splitlines())
except Exception as error:
    result["errors"].append(f"Project API/import: {error!r}")

result["success"] = not result["errors"]
print(json.dumps(result, indent=2, ensure_ascii=False))
raise SystemExit(0 if result["success"] else 1)

