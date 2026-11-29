# Code Index

**How the code is laid out**
- The code keeps its original layout. The dated experiment folders import each other through relative paths such as `EXP / 'multimodal-core3-20261122'`; regrouping them would break those imports.
- This index maps functional areas to files. Paths starting with `prior-work/`, `project/` or `results/` are relative to the repository root; all other folder names are under `project/experiments/`.
- **"Executed?"** means outputs or logs for that code exist in the original project. They were not rerun here unless [reproducibility.md](reproducibility.md) says so.
- Per-file details, with source path, SHA-256 and execution evidence, are kept in the private audit manifest, not in this repository.

## Preprocessing: clips, decoding, frames

| Purpose | Files | Executed? |
|---|---|---|
| Video decoding audit (134 videos) | `prior-work/video-audits/2026-11-19-decode-0J2TKc/audit.py` | yes |
| Rally candidate extraction | `project/rally-20261119-1uEd7X/extract.py`, `scout.py` | yes |
| Match point extraction (18) | `project/match-points-20261120-xN9aCS/extract_selected.py`, `refine_boundary.py`, `boundary_probe.py` | yes |
| Full-match segmentation (ZA) | `project/experiments/fullmatch-zverev-alcaraz-20261123/segment_points.py`, `validate_boundaries.py` | yes |
| AF segmentation | `project/experiments/af-independent-eval-20261125/scripts/probe_af.py`, `segment_af.py` | yes |
| Variable frame sampling | `project/experiments/fullmatch-zverev-alcaraz-20261123/extract_frames_var.py`; `tennisvl-qlora-20261128/scripts/extract_frames.py` | yes |
| TennisVL parsing, label mapping, ranged download | `project/experiments/tennisvl-integration-20261127/scripts/*.py`; `tennisvl-qlora-20261128/scripts/labels.py`, `prep_data.py`, `download_clips.py`, `check_alignment.py` | yes |
| WebM previews for the web tool | `project/semiauto-commentary/prepare_previews.py` | yes |

## Labelling and review

| Purpose | Files | Executed? |
|---|---|---|
| Review web server (8765) | `project/semiauto-commentary/server.py`, `domain.py`, `static/` | yes (used for all own labels) |
| Stores: review / additional / match / last shot / AF | `review_store.py`, `additional_store.py`, `match_store.py`, `lastshot_store.py`, `af_label_store.py` | yes |
| Export | `export_review.py` | yes |
| Web-tool tests | `project/semiauto-commentary/tests/` | yes, originally; they need private data, so they were not rerun |
| Data-collection workflow (Codex) | `project/match-data-prep-20261120-0tAVHH/workflow.py` | yes |
| AI analysis draft (not labels) | `project/match-ai-draft-20261120-F52x4C/infer_observations.py`, `infer_segments.py`, `build_draft.py` | yes |
| AF label checks and freeze | `project/experiments/af-independent-eval-20261125/scripts/check_labels_af.py`, `freeze_labels_af.py` | yes |
| TennisVL label decomposition and review | `project/experiments/tennisvl-decomposed-20261128/scripts/`, `tennisvl-label-review7-20261128/`, `tennisvl-visual-audit-20261128/` | yes |
| S2 cleaned training set | `project/experiments/tennisvl-s2clean-20261128/scripts/build_s2.py` | yes |

## Training

| Purpose | Files | Executed? |
|---|---|---|
| Phase 1: Qwen3-VL-2B QLoRA (Windows) | `prior-work/Tennis_VLM_Final/train.py`, `build_forehand_sft.py`, `plot_loss.py` | yes, on Windows |
| Text commentary QLoRA (F01) | `project/experiments/finetune-20261121-d9de859ba5/train_lora.py`, `common.py` | yes |
| Multimodal QLoRA on own data (F02–F05) | `multimodal-smoke-20261122-1160ee81/`, `multimodal-events-20261122-v2/`, `multimodal-core3-20261122/core3_fold.py`, `mm-retrain-prep-20261124/train_v3.py` | yes |
| ZA adaptation / F-type and H-type / post-end (F06–F08) | `za-adapt-20261125/run.py`, `hier-finish-20261125/hier.py`, `postend-exp1-20261127/` | yes |
| Korean commentary QLoRA v2 (C02, not connected) | `commentary-qlora-v2-prep-20261127/train_v2.py`, `build_data.py`, `factcheck/` | yes |
| **TennisVL QLoRA (r1, balanced_pw)** | `project/experiments/tennisvl-qlora-20261128/scripts/train.py` | yes |
| End-focus / S2 | `tennisvl-endfocus-20261128/scripts/`, `tennisvl-s2clean-20261128/scripts/run.py` | yes |

## Inference

| Purpose | Files | Executed? |
|---|---|---|
| 4B smoke, video, input sweep | `prior-work/tennis-vlm-experiments/` | yes |
| Prompt and pipeline studies E01–E06 | `project/experiments/{eval,endfocus,two-stage,pipeline-diagnostic,natural-language,oracle-events}-20261121-*/` | yes |
| TennisVL validation inference and scoring | `tennisvl-qlora-20261128/scripts/evaluate.py` | yes (validation; `--final` test mode run once through the wrapper below) |
| **Official test subset (380), one run** | `official-test-r1-epoch2-20261129/scripts/` (`precheck.py`, `alignment_recheck.py`, `run_test.py`, `analyze.py`, `make_figures.py`, `report_assets.py`) | yes (2026-11-29); per-clip outputs not published |
| Dense / E0 / oracle sampling | `tennisvl-dense-infer-20261128/scripts/`, `tennisvl-bounce-sampling-20261128/scripts/` | yes |
| GPT API attempt | `af-independent-eval-20261125/gpt-api-eval-20261126/run_api_eval.py` | ran; **all 5 calls failed** |

## Korean commentary generation

| Purpose | Files | Executed? |
|---|---|---|
| Codex rule templates (first version) | `project/semiauto-commentary/domain.py` (current), `project/backups/semiauto-commentary-20261121-054524/domain.py` (Codex original) | yes |
| Generator v1 + tests | `project/experiments/commentary-bridge-tvl-20261128/bridge.py`, `test_bridge.py` | yes; **rerun here** |
| **Generator v2 (final)** + exhaustive test | `tennisvl-commentary-bridge-v2-20261128/bridge_v2.py`, `test_bridge_v2.py`, `compare_v1_v2.py` | yes; **rerun here** |
| Generator v3 / v3.1 | `tennisvl-commentary-bridge-v3-20261128/`, `tennisvl-commentary-bridge-v3_1-20261128/bridge_v3_1.py` | yes; v3 test **rerun here** |
| Demo (8771) | `project/service-demo-tvl-20261128/` | yes (needs private data file) |

## Evaluation, statistics, error analysis

| Purpose | Files | Executed? |
|---|---|---|
| Codex-era evaluator (reused) | `project/experiments/eval-20261121-9a6374022a/evaluate_outputs.py`; `final-eval-20261121-476a91c9ed/evaluate_final.py` | yes |
| AF one-shot evaluation | `af-independent-eval-20261125/eval-20261126/` | yes |
| r1 analysis, balanced_pw / S2 comparisons | `tennisvl-qlora-20261128/scripts/analyze_val.py`, `compare_bpw.py`; `tennisvl-s2clean-20261128/scripts/compare_s2.py`, `val_subsets.py` | yes |
| Error analysis, serve context, label sensitivity | `tennisvl-r1-error-analysis-20261128/scripts/`, `tennisvl-serve-context-20261128/scripts/`, `tennisvl-val-sensitivity-20261128/scripts/` | yes |
| Human evaluation A (UI + analysis) | `tennisvl-commentary-naturalness-review-20261128/`, `tennisvl-commentary-naturalness-analysis-20261128/`, `tennisvl-commentary-final-review-20261128/` | yes |
| Human evaluation B (UI, set builder, pre-registered analysis, integrity checks) | `tennisvl-commentary-bridge-v3_1-20261128/independent_eval/` (`build_eval_set.py`, `analyze_indep.py`, `review/`, `amendments/`, `integrity_checks/`) | yes |
| Final statistics | `tennisvl-commentary-indep-eval-final-analysis-20261129/scripts/` | yes |
| Thesis tables and figures | `project/thesis-final-results-20261129/scripts/make_tables_figures.py` | yes |
| README figures | `results/make_figures.py` | **rerun here** |

## Side experiments (not in the final system)

| Purpose | Files |
|---|---|
| Scoreboard OCR and winner | `scoreboard-feasibility-20261122/`, `scoreboard-winner-*-20261126/`, `scoreboard-ocr-*-20261128/` (separate CPU environment with rapidocr-onnxruntime) |
| Last-shot detection | `lastshot-feasibility-20261124/`, `lastshot-eval-20261125/` |
| Pose estimation | `pose-compare-20261128/`, `pose-compare-yolo26-20261128/` (separate CPU environment: mediapipe, ultralytics) |
| Linear probes, video dependency | `linear-probe-20261127/`, `linear-probe-temporal-20261127/`, `video-dependency-diag-20261127/` |
