from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
from transformers.video_utils import VideoMetadata

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
ROOT = Path(__file__).resolve().parent
VIDEO_TAG = "<video>"
SPLIT_SOURCES = {"train": {"#1", "#2", "#3"}, "val": {"#4"}, "test": {"#5"}}
SPLIT_SIZES = {"train": 12, "val": 5, "test": 3}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_records(path, videos):
    records = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        user, answer = row["messages"]
        if (user["role"], answer["role"]) != ("user", "assistant") or len(row["videos"]) != 1:
            raise ValueError(f"Expected one video and one user/assistant turn in {path}")
        prompt = user["content"]
        if not prompt.startswith(VIDEO_TAG) or prompt.count(VIDEO_TAG) != 1 or not answer["content"].strip():
            raise ValueError(f"Invalid prompt or answer in {path}")
        media = row["videos"][0]
        name = PureWindowsPath(media).name
        if videos is None:
            media_path = Path(media)
            if not media_path.is_absolute():
                raise ValueError("Provide --videos or set TENNIS_VIDEO_DIR for portable JSONL")
        else:
            media_path = videos / name
        if not media_path.is_file():
            raise FileNotFoundError(media_path)
        records.append((media_path, prompt.removeprefix(VIDEO_TAG), answer["content"]))
    return records


def load_split(data, split, videos):
    records = load_records(data / f"{split}.jsonl", videos)
    names = {path.name for path, _, _ in records}
    sources = {name.split("_FH_", 1)[0] for name in names}
    if len(records) != SPLIT_SIZES[split] or len(names) != len(records) or sources != SPLIT_SOURCES[split]:
        raise ValueError(f"Unexpected count, duplicate clip, or original video in {split}")
    return records


def add_media_args(parser):
    parser.add_argument("--videos", type=Path, default=os.environ.get("TENNIS_VIDEO_DIR"))
    parser.add_argument("--data", type=Path, default=ROOT / "sft_data")
    parser.add_argument("--offline", action="store_true", help="Use the cached model revision only")


def cuda_device():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Use a CUDA-enabled PyTorch environment.")
    return torch.device("cuda", 0)


def load_processor(offline):
    return AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=offline)


def load_base(offline, training):
    device = cuda_device()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
        llm_int8_skip_modules=["visual", "lm_head"],
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        local_files_only=offline,
        device_map={"": device.index},
        quantization_config=quantization,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    model.config.text_config.use_cache = not training
    return model


def sample_video(path, frame_count, max_side):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or total < frame_count or fps <= 0:
            raise ValueError(f"Could not sample {frame_count} frames from {path}")
        indices = np.linspace(0, total-1, frame_count).round().astype(int).tolist()
        arrays = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Could not decode frame {index} from {path}")
            h, w = frame.shape[:2]
            scale = max_side / max(w, h)
            size = tuple(max(32, round(axis * scale / 32) * 32) for axis in (w, h))
            resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            arrays.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    pixels = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()
    metadata = VideoMetadata(total_num_frames=total, fps=fps, duration=total/fps, frames_indices=indices)
    media_info = {"source_indices": indices, "source_fps": fps, "width": size[0], "height": size[1],
                  "sampled_rgb_sha256": hashlib.sha256(pixels.numpy().tobytes()).hexdigest()}
    return pixels, metadata, media_info


def encode_video(processor, record, frame_count, max_side, supervised=False):
    path, prompt, answer = record
    frames, metadata, info = sample_video(path, frame_count, max_side)
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Qwen expands the video placeholder during processing. Process only the prefix
    # with the video, then append the tokenized assistant suffix after that prefix.
    batch = processor(
        text=[prompt_text], videos=[frames], video_metadata=[metadata],
        do_sample_frames=False, do_resize=False, return_tensors="pt",
    )
    if "pixel_values_videos" not in batch or "video_grid_thw" not in batch:
        raise RuntimeError(f"Missing video tensors for {path.name}")
    grid = batch["video_grid_thw"][0].tolist()
    expected_video_tokens = int(np.prod(grid)) // processor.video_processor.merge_size**2
    prefix = batch["input_ids"]
    video_token_id = processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")
    if int(prefix.eq(video_token_id).sum()) != expected_video_tokens or expected_video_tokens <= 0:
        raise RuntimeError(f"Video token count disagrees with video grid for {path.name}")
    info.update(video_grid_thw=grid, video_tokens=expected_video_tokens, prompt=prompt)
    if supervised:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
        full_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        if not full_text.startswith(prompt_text):
            raise ValueError("Assistant turn does not start after the generation prefix")
        suffix = full_text[len(prompt_text):]
        suffix_ids = processor.tokenizer(suffix, add_special_tokens=False, return_tensors="pt")["input_ids"]
        if suffix_ids.numel() == 0:
            raise ValueError("Assistant answer produced no tokens")
        batch["input_ids"] = torch.cat((prefix, suffix_ids), dim=1)
        batch["attention_mask"] = torch.ones_like(batch["input_ids"])
        if "mm_token_type_ids" in batch:
            mm_types = batch["mm_token_type_ids"]
            batch["mm_token_type_ids"] = torch.cat((mm_types, torch.zeros_like(suffix_ids, dtype=mm_types.dtype)), dim=1)
        batch["labels"] = torch.cat((torch.full_like(prefix, -100), suffix_ids), dim=1)
        info["supervised_tokens"] = suffix_ids.numel()
    return dict(batch), info


def generate(model, processor, batch, max_new_tokens, *, with_stats=False):
    with torch.inference_mode():
        ids = model.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)
    answer_ids = ids[0, batch["input_ids"].shape[-1]:]
    answer = processor.decode(answer_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if not with_stats:
        return answer

    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
    count = answer_ids.numel()
    last = int(answer_ids[-1]) if count else None
    reached_eos = last in eos_ids
    reached_limit = count >= max_new_tokens
    if reached_eos:
        finish_reason = "eos"
    elif reached_limit:
        finish_reason = "token_limit"
    else:
        finish_reason = "other"
    return answer, {
        "generated_tokens": count,
        "last_token_id": last,
        "eos_token_ids": eos_ids,
        "ended_with_eos": reached_eos,
        "reached_token_limit": reached_limit,
        "finish_reason": finish_reason,
    }
