# Official Test Evaluation (one run, 2026-11-29)

> **Note (Dec 2026).** This page is the November one-shot test of **r1 epoch 2** on the "official test 380" subset. The final model was later changed to **B_s42_e2** and evaluated once on **test-B**: different clips from the same 19 matches ([final_model.md](final_model.md)). The two test sets are not interchangeable.

**What was evaluated**
- The frozen final configuration: **Qwen3-VL-4B-Instruct + QLoRA r1 epoch 2**, with the **rule-based Korean generator v2**.
- It was evaluated once on a held-out subset of the TennisVL official test split.

**What was not done afterwards**
- No training.
- No checkpoint change, prompt change or model re-selection.
- No repeated run.

Code: [`project/experiments/official-test-r1-epoch2-20261129/scripts/`](../project/experiments/official-test-r1-epoch2-20261129/scripts). Aggregated results: [`results/metrics/official_test_*.json|csv`](../results/metrics). Per-clip predictions and labels are not published (TennisVL terms unconfirmed).

## 1. Protocol

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3-VL-4B-Instruct` rev `ebb281ec`, 4-bit NF4 |
| Adapter | r1 epoch 2. SHA-256 checked against the training report before the run: identical. |
| Frames | variable16: 8 frames for clips ≤ 5 s, 12 for ≤ 10 s, otherwise 16; longest side 640 px. The frames already extracted earlier were reused. |
| Prompt / decoding | Identical to training and validation (`PROMPT5`). Greedy, max 64 new tokens. |
| Evaluation code | The validation script `tennisvl-qlora-20261128/scripts/evaluate.py`, unchanged, in `--final` mode. Only the output root was redirected, through `run_test.py`. |
| Hardware | RTX 4070 12 GB. No other GPU process ran before or during the run; peak reserved memory 4.27 GiB. |
| Statistics | Exact McNemar test against always-server; match-clustered bootstrap (B = 4,000, seed 0). Same code as the validation analysis, which reproduces the validation p = 0.12. |

## 2. Test data

- **Source.** `test.jsonl` holds the official TennisVL test matches, with 20 points sampled per match: 20 matches, 400 points. It is a **subset** of the official test split, not all of it.
- **400 → 380.** One match (a Ruud–Alcaraz final, 20 points) is listed in `split.json → final_test_exclusions` because its labels and video were misaligned in time. That exclusion was recorded with `decided_before_any_test_eval: true`.
  - Rechecking with the original alignment rule found exactly 20 misaligned test clips. All of them belong to that match, and they are all of its clips.
  - `evaluate.py` contains no exclusion logic, so the exclusion was applied through the input file.
- **Overlap with training and validation** (precheck):

  | Unit | Overlap |
  |---|---|
  | Clip IDs | 0 |
  | Match IDs | 0 |
  | Video SHA-256 | 0 |
  | **Players** | **21 of 21** test players appear in training; 13 of them also in validation |

  So the result shows **generalisation to new matches, not to unseen players**.
- **Label distribution.**
  - Server wins 237, receiver wins 143.
  - End phase: serve 117, rally 263.
  - Last shot: serve 38, forehand 186, backhand 156.

## 3. Results (all 380 points; 0 parse failures, so the valid-output basis is identical)

| Metric | Validation 340 | Official test 380 |
|---|---|---|
| Server identification | 0.997 | **0.990** |
| Point-winner accuracy | 0.712 | **0.700** |
| Point-winner macro-F1 (server-win / receiver-win) | 0.632 | **0.648** |
| Server-win recall / precision | 0.877 / — | 0.869 / 0.713 |
| Receiver-win recall / precision | 0.375 / — | **0.420** / 0.659 |
| Shot count exact / ±1 / MAE | 0.638 / 0.924 / 0.49 | **0.650 / 0.937 / 0.46** |
| Last shot | 0.579 | **0.555** |
| End phase | 0.965 | **0.932** |
| All 5 fields correct | 0.297 | **0.297** |
| Predicted server-win rate (true) | 0.794 (0.671) | 0.761 (0.624) |
| Same metric with the independent descriptive labels (`gold_desc`, n = 373) | — | winner 0.700 |

![Validation vs test](../results/figures/official_test_vs_validation.png)
![Class-wise](../results/figures/official_test_classwise.png)

## 4. Baseline comparison (always predict "server wins")

| | r1 epoch 2 | Always-server | Difference |
|---|---|---|---|
| Accuracy | 0.700 | 0.624 | **+7.6 pp**, 95 % CI [+2.4, +12.6] pp |
| Macro-F1 | 0.648 | 0.384 | +0.264, CI [+0.200, +0.321] |
| Server-win recall | 0.869 | 1.000 | — |
| Receiver-win recall | 0.420 | 0.000 | — |
| McNemar (r1 only correct : baseline only correct) | 60 : 31 | | **p = 0.0031** |

- **By match.** r1 beat the baseline in 13 of 19 matches, tied in 1 and lost in 5.
- **Validation and test differ in significance mainly because the baseline moved.** r1 changed little (0.712 → 0.700), while the true server-win rate is 0.624 on the test against 0.671 on validation.

## 5. Error analysis

**Winner errors (114)**
- Receiver-won points predicted as server wins: 83.
- Server-won points predicted as receiver wins: 31.

**Winner accuracy by rally length**

| Shots | n | r1 | Always-server |
|---|---|---|---|
| 1–2 | 131 | 0.824 | 0.832 |
| 3–4 | 98 | 0.633 | 0.561 |
| 5+ | 151 | 0.636 | 0.483 |

Double-fault-type points (1 shot, serve phase, receiver wins): **0/8**, the same as on validation.

**Winner accuracy by tournament and surface**

| Tournament (surface) | n | r1 | Always-server | Training clips |
|---|---|---|---|---|
| Australian Open (hard) | 120 | 0.767 | 0.742 | 1,294 |
| US Open (hard) | 80 | 0.750 | 0.675 | 1,330 |
| Roland Garros (clay) | 100 | 0.710 | 0.540 | 394 |
| **Wimbledon (grass)** | 80 | **0.538** | 0.500 | **95 (3 %)** |

- **Grass.** Validation contained no Wimbledon match. The low grass result is consistent with a training-data gap, but that cause was **not tested**, and there are only 4 matches.
- **Last shot.** Backhand was predicted 0 times; 155 of the 156 true backhands were labelled forehand.
- **Shot count error distribution.**

  | Absolute error | Points |
  |---|---|
  | 0 | 247 |
  | 1 | 109 |
  | 2 | 17 |
  | ≥ 3 | 7 |

![Confusion matrices](../results/figures/official_test_confusion_matrices.png)

## 6. Korean commentary (v2) on the test predictions

| | Test 380 | Validation 340 |
|---|---|---|
| Sentences generated (no hold, no fallback) | 380 | 340 |
| **Input facts preserved** (sentence re-read = VLM output) | **380/380** | 340/340 |
| **All stated facts correct vs labels** | **0.489** | 0.462 |
| Winner stated correctly | 0.700 | 0.712 |
| Critical (winner or server wrong) / major (shots off by ≥ 2) / minor | 117 / 11 / 66 | 98 / 19 / 66 |

- **Preservation is not correctness.** Fact preservation means the generator does not invent or alter facts. Whenever the VLM is wrong, the sentence is wrong too.
- **No human evaluation of the test sentences.** Fluency and broadcast suitability were not rated, so no quality claim is made from this run.

## 7. Timing

| | Value |
|---|---|
| 380 clips | 1,512 s inference loop (25.2 min); 1,520 s including model load |
| Per clip | mean **3.96 s**, median 3.97 s, max 4.44 s |
| Of which | 3.81 s GPU generation, 0.15 s frame loading and preprocessing |
| By frame count | 8 frames 3.71 s, 12 frames 3.98 s, 16 frames 4.23 s |

- Video decoding, frame extraction and point segmentation are **excluded**, so this is not real-time.
- Earlier documents quoted ≈ 1.5–1.75 s per clip. The reason for the difference was not investigated; this run limited the CPU to 4 cores.

![Inference time](../results/figures/official_test_inference_time.png)

## 8. Limits of this result

- One run with one training seed.
- The test is a sampled subset of the official split, and all test players are in the training data.
- The grass-court sample is small.
- The commentary was checked automatically, not by human raters.
