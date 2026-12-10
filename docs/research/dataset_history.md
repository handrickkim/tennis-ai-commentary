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

## 6. Why the English reference commentary was not a training target

> **Added on 2026-12-10, after the final presentation.** A question at the presentation was whether the model learned from real commentators and why the English reference commentary in TennisVL was not used. This section collects the answer from existing records. No experiment was run for it, and no earlier number was changed.
>
> **[Record]** marks a fact taken from research records or code. **[Interpretation]** marks a design reading added afterwards.

### 6.1 What was actually trained

- **[Record] No broadcast commentary was collected or trained on.**
  - The final model B_s42_e2 learns one target per clip: the 5-field JSON.
  - `project/experiments/tennisvl-qlora-20261128/scripts/train.py` builds it with `target_text()`, which serialises only `server, shot_count, last_shot, end_phase, point_winner`.
  - B reuses that `train.py` unchanged (`addl-research-20261201/B/scripts/run.py`). Its data rows still carry a `commentary_en` field, but the trainer never reads it.
- **[Record] Earlier commentary QLoRAs used Korean sentences made inside this project.**
  - F01 used the researcher-reviewed gold commentary of 18 own points.
  - C02 used synthetic phrase-bank drafts.
  - Neither used broadcast speech, and neither is part of the final system ([experiment_history.md](experiment_history.md), [decisions.md](decisions.md) D14–D15).
- **[Record] TennisVL contains real commentator speech only in its test split.**
  - That field is `audio_transcription`. It is not in the training split, so it was never a training option.

### 6.2 What the English reference commentary is

- **[Record] The field.**
  - `commentary_en` exists for all 35,480 TennisVL training clips.
  - It is English, 5–60 words, median 33.
- **[Record] How it was produced.**
  - Per the TennisExpert paper (arXiv 2603.13397v2 §3.1.3–3.1.4, App. B), it is not a human transcript.
  - It was synthesised by Gemini 3 Pro from three inputs: WhisperX transcripts of the broadcast audio, TennisAbstract shot records, and match metadata.
- **[Record] It needs information that is not in the video.**
  - A keyword-rule estimate on the 35,480 training clips found that **93.2 %** mention at least one item a video-only model cannot verify:

    | Item | Share of clips |
    |---|---|
    | Player names | 88.7 % |
    | Score or match situation | 62.0 % |
    | Psychology or flow | 32.7 % |
    | Statistics or rankings | 2.8 % |

  - Examples: "the world number one", "battling blistered toes", "consolidate the break", "leveled at 4-all in the second set".
  - This is an automatic English keyword estimate. **It was not checked by a person**, so it has both false positives and misses.
- **[Record] It sometimes disagrees with the metadata.**
  - In 12 random clips, 2 disagreed. For example, the metadata says "Khachanov winner" while the text describes an unforced error by the opponent.
  - These are examples, not a rate.

### 6.3 Why the five fields

- **[Record] The original reason (Nov 27).**
  - `labels.py` keeps "only fields that can be derived reliably" from the raw annotations, with "no invented labels" ([decisions.md](decisions.md) D8).
  - Clips that fail its consistency checks are excluded (§4 and the S2 note).
- **[Record] Agreement with the independent descriptive annotations of the test split.**
  - Server 100 %.
  - Point winner 92.4 % (3,290/3,560, before the consistency filter).
  - Shot count 85 %.
  - After the filter (n = 3,125): server 1.000, winner 0.930.
  - These measure **label reliability**. They are not model results.
- **[Record] The reference-commentary analysis came later.**
  - The analysis in §6.2 was done on Dec 3, after r1 and before B was approved. It is a **post-hoc validity check** of the November design, not the reason the design was chosen.
- **[Interpretation] Why reliable structured fields fit a video-only model.**
  - Each of the five fields is decided by what happens on court, so the video contains the evidence.
  - Their values are discrete, so every prediction can be scored automatically, with confidence intervals and a fixed selection protocol.
  - Free commentary has a single reference per clip. Its facts would first have to be extracted again before they could be scored.

### 6.4 Risk of training on the reference text

- **[Interpretation] What the model would likely learn.**
  - The model sees only up to 16 frames. Training it to reproduce text that depends on names, scores, statistics and context would likely teach it to **produce such details without evidence**, that is, to hallucinate them.
- **[Record] This was not measured directly.**
  - No model was trained on `commentary_en` in this project. The risk is an expectation, not an observed result.
- **[Record] The closest related evidence.**
  - The Phase-1 2B model "hallucinated badly" (README, *Model Training*).
  - In G2, the untuned 4B model's stated 5-field facts were correct only 0.58 of the time ([final_model.md §5.3](../final_model.md)).
- Further reasons recorded on Dec 3:
  - the text is English while the service speaks Korean;
  - the project had no evaluation for free commentary.

Sources (research server, not in this repository): `domain_1203/DOMAIN_TRAINING_REVIEW.md` §1–4, `presentation_1203/DATASET_DESIGN_RATIONALE.md` §1–4, `multitask_1203/MULTITASK_DESIGN.md` §2. System-level reasoning, M1 and future work: [final_model.md §7](../final_model.md#7-design-rationale-recognition-first-rule-based-wording).
