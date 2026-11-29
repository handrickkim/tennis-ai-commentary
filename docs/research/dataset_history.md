# Dataset History

None of the datasets below are in this repository. The tables describe what existed, which code produced it, and what it was used for. ZA and AF are **match abbreviations** (Zverev–Alcaraz, Alcaraz–Fritz), not people.

## 1. Prior work — forehand clips (Windows, Nov 13–14)

| Input | Processing | Output | Used by |
|---|---|---|---|
| 5 source videos, Windows only | Manual clip cutting; the cutting script is **not** on the server | 20 clips of 2–4 s | — |
| 20 clips | `prior-work/Tennis_VLM_Final/build_forehand_sft.py` | SFT JSONL, labels for 20 clips: train 12 (#1–#3) / val 5 (#4) / test 3 (#5) | W1, X00 |

## 2. Server videos and the forehand review (Nov 19)

- 134 videos were transferred to the server: 131 new and 3 duplicates.
- `prior-work/video-audits/2026-11-19-decode-0J2TKc/` decoded all of them (134/134).
- Forehand candidates were extracted and reviewed in Windows Excel.
- That work stopped when the topic changed to match commentary.

## 3. Own match data (Nov 20–26)

| Data | Size | Produced by | Role |
|---|---|---|---|
| M01–M04 points | 18 | `project/match-points-20261120-xN9aCS/extract_selected.py` (from 4 match videos) | Prompt and pipeline evaluation (E01–E06), first text QLoRA (F01) |
| AI analysis draft | 18 | `project/match-ai-draft-20261120-F52x4C/` (Qwen3-VL-4B observations) | **Draft only; not labels** |
| `gold-final` | 18 (11 reviewed + 7 pending) | Windows Excel, uploaded and validated on the server Nov 21 02:53 | E01–E06 scoring |
| `gold-reviewed` | 18 (all reviewed) | Web review in `project/semiauto-commentary/` (`review_store.py`, `export_review.py`) | F01, re-scoring |
| ADD | +28 → `gold-combined` 46 | `additional_store.py` | F02 |
| `gold-mm-events-v2` | 46 | Rule normalisation: 55-row log of session assignment and shot-count rules | F03, F04 |
| ZA | 80 (84 candidates, 4 excluded) | `project/experiments/fullmatch-zverev-alcaraz-20261123/` segmentation + `match_store.py` labelling | F05–F08, O02 |
| v3 training view | 124 = 44 + 80 | `project/experiments/mm-retrain-prep-20261124/prepare_v3.py`, `validate_data.py` | F05 and later own-data runs |
| AF | 128 labelled → **122 frozen** | `project/experiments/af-independent-eval-20261125/scripts/` segmentation + `af_label_store.py` labelling | One-shot evaluation only (V01–V03, O01). **Never used for training.** |

**Splits and their weak points**
- Own data was split by match or session. The two ZA sets come from the **same match**.
- Training on ZA set 1 and evaluating on set 2 is therefore development evaluation, not independent evaluation.
- AF was labelled separately for that reason.

## 4. TennisVL (Nov 27–28) — data of the final VLM

| Step | Code | Result |
|---|---|---|
| Raw annotations and clip archive | `project/experiments/tennisvl-integration-20261127/scripts/` | Rally metadata; HTTP-range download from the public archive |
| Five-field labels | `tennisvl-qlora-20261128/scripts/labels.py` | Only fields that can be derived reliably from the annotations. Point-ending cause (out / net) is **not** derivable. |
| Match-level split, seed 42 | `prep_data.py` | train 3,113 / val 340 / test 400. No clip or match overlap; 3,853 unique clip IDs. |
| Clip download | `download_clips.py` (with CRC check) | 3,853 clips |
| Frames | `extract_frames.py` (variable16) | 8/12/16 frames by clip length, longest side 640 px. In val: 8 frames for 102 clips, 12 for 144, 16 for 94. |
| Alignment check | `check_alignment.py` | One test match (a Ruud–Alcaraz match) excluded **before** any evaluation → test 380 |
| S2 cleaning | `tennisvl-s2clean-20261128/scripts/build_s2.py` | 2,997 clips: 116 removed, 9 relabelled after label decomposition and 24 human checks |

**How each TennisVL split was used**

| Split | Use | Caveat |
|---|---|---|
| train 3,113 | r1, balanced_pw, endfocus training | 27 of 29 validation players also appear here |
| train 2,997 (S2) | S2 training | Validation labels were not cleaned |
| val 340 (17 matches) | Model selection, development evaluation, commentary development | **Reused many times → optimistic** |
| test 380 (subset of the official test split, 19 matches) | One final evaluation of the frozen model | Evaluated once on 2026-11-29; all players also in training |
| 108 train clips | Human evaluation B (gold labels as input) | Tests wording, not the VLM |

## 5. What the final r1 model was trained on

- **Only** the TennisVL training split (3,113 clips).
- No own-data points, no ZA, no AF.
- The earlier own-data model F42 was evaluated on validation 340 only as a comparison.
