# Reproducibility

## Environment used in the research

| Item | Value |
|---|---|
| GPU (server) | NVIDIA GeForce RTX 4070, 12 GB (12,282 MiB reported) |
| GPU (Phase 1) | RTX 4060 Laptop, 8 GB, Windows 10, CUDA 12.6 |
| Python | 3.11.18 on the server (`tennis-vlm-env`); 3.11.17 on Windows |
| PyTorch | 2.14.1+cu126 (torchvision 0.29.1) |
| transformers / peft / bitsandbytes / accelerate | 5.22.2 / 0.21.3 / 0.50.2 / 1.15.0 |
| Others | opencv-python 5.0.0.93, numpy 2.4.6, pillow 13.0.0, safetensors 0.8.0, huggingface_hub 2.4.0, matplotlib 3.11.2 |
| Side environments | OCR: Python 3.12, rapidocr-onnxruntime 1.4.4, onnxruntime 1.32.0 (CPU). Pose: Python 3.12, mediapipe 1.2.3, ultralytics 8.4.220, CPU torch. |
| Base model | `Qwen/Qwen3-VL-4B-Instruct` revision `ebb281ec70b05090aa6165b016eac8ec08e71b17` (Phase 1: `Qwen/Qwen3-VL-2B-Instruct` revision `89644892…`) |

`requirements.txt` lists only what the main pipeline needs.

## Run configurations (`configs/`)

| File | Run |
|---|---|
| `tennisvl_qlora_r1.json` | Final VLM (r1): natural sampler, 2 epochs, seed 42 |
| `tennisvl_qlora_s2.json` | S2: same recipe, cleaned train set (2,997) |
| `tennisvl_qlora_balanced_pw.json` | Winner-balanced sampler |
| `tennisvl_qlora_endfocus.json` | End-weighted frame manifest |
| `tennisvl_qlora_smoke40b.json` | 40-clip smoke run after the memory fix |
| `windows_qwen2b_full_qlora.json` | Phase 1 Qwen3-VL-2B QLoRA (fields of the original result file, without per-frame data) |

These are the configs written by the training scripts themselves; the hyper-parameters are not re-typed by hand.

## Commands as run

```bash
# data (TennisVL access required)
python project/experiments/tennisvl-qlora-20261128/scripts/prep_data.py
python project/experiments/tennisvl-qlora-20261128/scripts/download_clips.py
python project/experiments/tennisvl-qlora-20261128/scripts/extract_frames.py
# training (GPU)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -I -B project/experiments/tennisvl-qlora-20261128/scripts/train.py train --tag r1 --epochs 2
python project/experiments/tennisvl-qlora-20261128/scripts/train.py train --tag balanced_pw --epochs 2 --sampler balanced_pw
python project/experiments/tennisvl-s2clean-20261128/scripts/run.py train --tag s2 --epochs 2 --sampler natural --seed 42
# evaluation (GPU)
python project/experiments/tennisvl-qlora-20261128/scripts/evaluate.py --data tvl_val --systems base,f42,r1/epoch1,r1/epoch2
python project/experiments/tennisvl-s2clean-20261128/scripts/run.py eval --data tvl_val --systems s2/epoch1,s2/epoch2
# official test subset, run once on 2026-11-29 (wrapper around the unchanged evaluate.py --final):
python project/experiments/official-test-r1-epoch2-20261129/scripts/precheck.py     # builds the 380-point input, overlap checks
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -I -B project/experiments/official-test-r1-epoch2-20261129/scripts/run_test.py
python project/experiments/official-test-r1-epoch2-20261129/scripts/analyze.py
```

## Paths

**Self-relative paths.** Most scripts locate their inputs relative to their own folder (`Path(__file__)`). Those work unchanged once the data sit where the scripts expect them, for example `project/experiments/tennisvl-qlora-20261128/data/`.

**Server absolute paths.** Some scripts, mostly early (Codex-era) ones, used absolute paths on the research server. In this public copy:
- in Python, a string that started with the server path now starts with `_WS`, defined at the top of the file as `os.environ.get('TENNIS_WORKSPACE', '/path/to/workspace')`;
- in shell scripts, the server path became `${TENNIS_WORKSPACE:?set TENNIS_WORKSPACE}`;
- in comments, reports and docstrings, it became the text `$TENNIS_WORKSPACE`.

**Setting `TENNIS_WORKSPACE`.** Point it at a directory with the original layout:

```
$TENNIS_WORKSPACE/
├── tennis-commentary/          # = project/ in this repository, plus the private data
├── LLM/Tennis_VLM_Final/       # = prior-work/Tennis_VLM_Final
├── tennis-vlm-env/             # Python environment
└── .cache/tennis-vlm/huggingface/hub   # model cache
```

## Reproducibility levels

| Level | What |
|---|---|
| **Executed and verified for this release** (2026-11-29, CPU, on a scratch copy of this repository) | Generator v1 tests: 11/11 pass. Generator v2 exhaustive test: 9,216 combinations, 0 failures, 36 templates, the same as the stored result. Generator v3 test: pass. `bridge_v2` usage example in the README. `results/make_figures.py` regenerates all four figures from `results/metrics/`. The commands are in `tests/run_cpu_checks.sh`. |
| **Existing execution record confirmed** | Official test subset run (2026-11-29, aggregated results in `results/metrics/official_test_*`); TennisVL QLoRA r1, balanced_pw, endfocus, S2 (`config.json`, step logs, training reports, evaluation summaries); every experiment in [research/experiment_history.md](research/experiment_history.md) marked as run; Phase 1 Windows training (result JSON copied to the server). |
| **Static code check passed** | All Python files compile. Every local import resolves to a file in this repository. Core modules import (`bridge.py`, `bridge_v2.py`, `labels.py`, `semiauto-commentary/domain.py`). |
| **Needs external data or models** | All training and VLM inference (TennisVL clips, Qwen3-VL weights, a GPU); both demos (private `demo_tvl_data.json`, review data); the web-tool tests in `project/semiauto-commentary/tests/`, which fail at once on missing data or arguments; the statistics scripts that read item-level ratings. |
| **Not verified** | Phase 1 code on Windows; the OCR and pose side environments; demo servers were not started; the GPT API script, which failed in the research and has no credentials here. |

## Not included, to be prepared by the user

- TennisVL annotations and clips. Obtain them from the dataset authors; the terms of use were not confirmed.
- Own-data videos and labels (M01–M04, ADD, ZA, AF). These are broadcast footage and are not distributed.
- LoRA adapters (r1, S2 and others, 132 MB each) and base-model weights.
- Item-level human-evaluation ratings and memos, which come from raters.

## Missing materials (not on the research server)

- The Windows script that cut the 20 forehand clips.
- The Windows Excel editing history behind `gold-final`. Only the uploaded file and its hashes exist.
- The Windows Codex session records (summarised in an external audit; not available as files here).
- Any record of a Gemini review.
