# TennisCast AI

**Automated Tennis Commentary Using Fine-Tuned Multimodal LLMs**

*Tennis video understanding with Qwen3-VL-4B + QLoRA on one 12 GB GPU, a rule-based Korean commentary generator, and a web service that turns a full-match video into a commented point timeline.*

[한국어 README](README.ko.md)

This is the record of an undergraduate LLM course project (Nov 13 – Dec 5, 2026), kept as a research and engineering portfolio. It contains:
- the code that was actually run;
- aggregated results;
- the decisions behind them, including failed experiments.

It does **not** contain videos, frames, labels, or model weights (see [Data and Model License](#data-and-model-license)).

| | |
|---|---|
| **Problem** | Given broadcast tennis video, state *who served, how many shots, how the point ended and who won it* in Korean, without inventing facts. |
| **Approach** | A QLoRA-tuned vision-language model extracts a 5-field JSON per point. A deterministic generator writes the Korean sentence from those fields only. |
| **Final system** | **Qwen3-VL-4B-Instruct + QLoRA adapter `B_s42_e2`** (6,442 TennisVL clips) + **rule-based generator v2**, served by a local web app. Upload → point segmentation → inference → commentary → timeline. |
| **Held-out result** | **test-B** (380 clips, 19 matches, evaluated once): point-winner macro-F1 **0.627 → 0.713** against the previous model r1 (+0.086, 95 % CI [0.037, 0.140], McNemar p = 0.029). Server identification 0.997. |
| **Service check** | A **343 MB full-match video** (679 s) was processed in **426 s**: 51 points segmented, **51/51 processed with 0 system failures**. Peak GPU memory 4.5 GiB, peak server RAM 2.3 GiB. This is processing success, not prediction accuracy. |
| **Research extension** | A separate shot-technique adapter (6 classes) reached **macro-F1 0.53, accuracy 0.58**, and passed all pre-registered criteria S1–S4. It is **not deployed** because absolute accuracy is too low. |
| **Status** | Research prototype. Post-match processing; **not real-time**. No public demo. |

**Reading the headline numbers**
- **Baseline.** On test-B the server wins 229 of 380 points (0.603). Always predicting "server wins" would give accuracy 0.603 and a point-winner macro-F1 of about 0.38 (computed from that rate). `B_s42_e2` reaches accuracy 0.726 and macro-F1 0.713; r1 reaches 0.674 and 0.627 (`results/metrics/test_b_final_compare.json`).
- **Comparison conditions.** Both models were scored on the same 380 clips from 19 matches. They differ in training data (r1: 3,113 clips; B: 6,442 clips), so the gain includes the effect of more data. Each model has a single seed, and all test players also appear in the training data.

---

## Contents

1. [Project Overview](#project-overview)
2. [System Architecture](#system-architecture)
3. [Dataset](#dataset)
4. [Model Training](#model-training)
5. [Experimental Results](#experimental-results)
6. [Shot Technique Classification](#shot-technique-classification)
7. [Web Application](#web-application)
8. [Engineering Challenges](#engineering-challenges)
9. [Limitations and Future Work](#limitations-and-future-work)
10. [Tech Stack](#tech-stack)
11. [Installation and Usage](#installation-and-usage)
12. [Repository Structure](#repository-structure)
13. [Research Timeline](#research-timeline)
14. [References](#references)
15. [Data and Model License](#data-and-model-license)
16. [Acknowledgements](#acknowledgements)

## Project Overview

**Background**
- The project began as free-form video description: a fine-tuned 2B VLM describing a forehand swing.
- That approach kept producing confident errors:
  - racket–ball contact that was not visible;
  - repetition;
  - Chinese characters mixed into Korean;
  - wrong player positions.
- After the topic changed to match commentary (Nov 19), a wrong fact became the main risk: who served, who won the point.

**Problem**
- Free-form VLM output is fluent but unreliable for facts.
- An untuned Qwen3-VL-4B mostly answered with a constant (§5.1).

**Goals**
1. Recognise a small, checkable set of facts per point:

   | Field | Values |
   |---|---|
   | `server` | top / bottom player (screen position) |
   | `point_winner` | top / bottom player |
   | `shot_count` | shots including serve, capped at 12 |
   | `last_shot` | serve / forehand / backhand |
   | `end_phase` | serve phase (ace, double fault, return error) or rally phase |

2. Write Korean commentary that can only say what was recognised.
3. Run the whole chain on real full-match video on a single RTX 4070 12 GB.

**Final result**
- Recognition model: `B_s42_e2`, chosen by a rule fixed before training and evaluated once on test-B.
- Wording: generator v2, a deterministic choice among 36 templates with a re-reading fact check.
- A local web service:
  - point-clip upload;
  - full-match upload with chunked streaming up to 10 GB;
  - automatic point segmentation;
  - per-point analysis;
  - Korean commentary with browser speech;
  - a timeline synchronised to the video;
  - JSON/text downloads.

Example: real output of `bridge_v2` for `server=bottom, winner=top, shots=7, end=rally`:

```
Player B 선수의 서브로 시작된 7구 랠리, 마지막에 Player A 선수가 포인트를 가져갑니다.
```

## System Architecture

```mermaid
flowchart LR
    A[Video upload<br/>point clip ≤ 200 MB<br/>or full match ≤ 10 GB, 10 MB chunks] --> B[Automatic point segmentation<br/>HSV histogram + court score per frame<br/>ZA / AF v2 rules]
    B --> C[Frame extraction<br/>8 / 12 / 16 frames by length<br/>longest side 640 px]
    C --> D[Qwen3-VL-4B-Instruct NF4<br/>+ QLoRA B_s42_e2<br/>vision encoder frozen]
    D --> E{{5-field JSON<br/>server · shot_count · last_shot<br/>end_phase · point_winner}}
    E --> F[Rule-based Korean generator v2<br/>validate → template → fact re-check]
    F --> G[Commentary + browser speech<br/>timeline.json · result.json · commentary.txt]
    E -. no server / winner .-> H[Hold: no sentence]
```

- **Separation.** Recognition (GPU) and wording (CPU, deterministic) are separate on purpose. Training them together (M1, §5.4) made recognition worse.
- **Names and causes.** Player names come from metadata, not from video. The point-ending cause (ace / out / net) is not a field, so the generator never states one.
- **Details:**
  - [docs/architecture.md](docs/architecture.md): generator internals;
  - [docs/web_service.md](docs/web_service.md): service, API, verification.

## Dataset

| Dataset | Size | Role | Used to train the final model? |
|---|---|---|---|
| Own match points M01–M04 (+ ADD) | 18 → 46 | Prompt and pipeline evaluation, first QLoRA runs | No |
| ZA (Zverev–Alcaraz) | 80 points | Own-data QLoRA development; set 1 used for the web rehearsal | No |
| AF (Alcaraz–Fritz) | 128 labelled, 122 frozen | One-shot evaluation of own-data models; full-match service check | No |
| TennisVL train, r1 / A | 3,113 clips | November model r1 | (previous model) |
| **TennisVL train, B** | **6,442 clips** (per-match cap 40) | **Final model B_s42_e2** | **Yes** |
| TennisVL validation 340 / **val-B 680** | 17 matches | Model selection only | No |
| TennisVL "official test 380" | 19 matches | One-shot test of r1 (Nov 29) | No |
| **test-B 380** | same 19 matches, **different clips** | **One-shot test of B_s42_e2 (Dec 4)** | No |
| Technique audit | 117 + 21 items, 39 matches | Label quality check for the technique study | — |
| Technique TC/TS | 898 train / 240 eval | Separate technique adapter | No (separate model) |

**Own data and tools**
- Labels were made with the project's own web tools:
  - `project/semiauto-commentary/`: point review, event correction, ZA/AF labelling;
  - `technique_1205/review_web/`: blind technique review.
- Every saved label records one reviewer ID.

**TennisVL**
- From the TennisExpert project (Liu et al., 2026).
- The 5 fields were converted from TennisVL metadata.
- An earlier check against the descriptive annotations found agreement of server 100 %, winner 92.4 %, shot count 85 %.

**Why the model is not trained on commentary** *(added 2026-12-10, after the final presentation)*
- **No real commentator speech was used for training.** The final model learns only the 5-field JSON. The Korean sentence comes from a rule generator.
- **Why not the TennisVL reference commentary (`commentary_en`)?**
  - It is English text synthesised by an LLM from broadcast transcripts, shot records and match metadata.
  - By a keyword estimate that was not checked by a person, 93.2 % of training clips mention names, scores, statistics or psychology that the video frames do not show.
  - Training a video-only model on it would likely teach it to invent such details. *(Design interpretation; not tested directly.)*
- **Why five fields:**
  - each can be derived reliably from the raw annotations;
  - each can be decided from the video;
  - each can be scored automatically.
- **Why separate stages:** every stated fact traces back to one predicted field, and fields that are often wrong can be left out of the sentence.
- **M1 is not a reference-commentary test.** M1 (§5.4) trained JSON plus *rule-generated Korean* commentary. It lowered winner accuracy, which supports keeping the stages separate.
- **Limitations:**
  - the system gives one factual sentence;
  - it does not state ending cause, technique, tactics or score context;
  - it makes no expert-level claim.
- Details:
  - [dataset_history.md §6](docs/research/dataset_history.md#6-why-the-english-reference-commentary-was-not-a-training-target);
  - [final_model.md §7](docs/final_model.md#7-design-rationale-recognition-first-rule-based-wording), which also covers possible future uses of the reference text.

**Leakage control**
- All splits are **by match**. Train vs val-B/test-B has 0 clip and 0 match overlap (`scripts/pre_test/leak_check.py`).
- test-B labels were sealed read-only before any December training. The set was evaluated once.
- **Players are shared.** All test players also appear in training, so the tests measure new points and matches, not unseen players.

More: [dataset history](docs/research/dataset_history.md), [labelling history](docs/research/labeling_history.md), [final_model.md §1](docs/final_model.md).

## Model Training

**Why Qwen3-VL-4B**
- It runs and trains in 4-bit on a 12 GB GPU.
- The 2B model (Phase 1) hallucinated badly.
- **8B could not be trained with the same settings:** CUDA OOM while building the model. 8B inference worked (7.36 GiB, 5.57 s/clip) ([final_model.md §5.1](docs/final_model.md)).
- **No 2B-vs-4B comparison** on the same data was run.

**Recipe** (identical for r1 and B; only the training data differs)

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen3-VL-4B-Instruct`, revision `ebb281ec` |
| Quantisation | 4-bit NF4 (bitsandbytes), double quantisation, bf16 compute |
| LoRA | r = 16, α = 32, dropout 0.05 on q/k/v/o/gate/up/down of every language-model layer (252 modules); vision encoder frozen |
| Optimiser | AdamW, lr 1e-4, batch 1 clip × gradient accumulation 4, max grad-norm 1.0, seed 42, 2 epochs |
| Frames | variable 8/12/16 by clip length, longest side 640 px |
| Output | one-line JSON with the 5 fields |
| Hardware | one RTX 4070 12 GB; `expandable_segments`, `empty_cache` after each backward, 11 GiB watchdog during training |

| Run | Clips | Steps | Time | Peak reserved |
|---|---|---|---|---|
| r1 (Nov) | 3,113 | 1,558 | 3.1 h | 11.59 GB* |
| **B_s42 (Dec)** | **6,442** | **3,222** | **6.6 h** | **10.81 GiB** |

\* as reported in November (GB).

![B_s42_e2 training loss](results/figures/b_s42_e2_training_loss.png)

*B_s42_e2 training loss per optimiser step (Korean labels). Only training loss was logged; selection used task metrics on val-B. November loss curves: [`training_loss.png`](results/figures/training_loss.png).*

**From r1 to B**
- **Labels.** November attempts to fix r1's server-win bias all failed or only shifted errors: balanced sampling, end-focused frames, label cleaning (S2), dense sampling.
- **Data.** December tested more data per match under a rule fixed before training. The primary metric is winner macro-F1; a gain must exceed 0.059 and its CI lower bound must be above 0.

| Run | Clips | val-B winner MF1 | Δ vs r1 |
|---|---|---|---|
| r1 = A_s42_e2 | 3,113 | 0.625 | — |
| A_s43_e2 (seed 43) | 3,113 | 0.566 | −0.059 |
| **B_s42_e2** | 6,442 | **0.704** | **+0.079 [0.037, 0.119]**, the only one meeting the rule |
| B_s43_e2 (seed 43) | 6,442 | 0.680 | +0.055 (below threshold) |
| D_s42_e1 | 21,236 (1 epoch) | 0.642 | +0.017 |

**What the table shows**
- Seed alone moves macro-F1 by about 0.06, so **stability is not claimed**.
- Doubling the data helped with both seeds, but only seed 42 cleared the rule.
- Details: [docs/final_model.md](docs/final_model.md).

## Experimental Results

### 5.1 Fine-tuning effect (val-B 680)

![val-B before/after](results/figures/val_b_finetune_before_after.png)

| Field | Untuned Qwen3-VL-4B | B_s42_e2 |
|---|---|---|
| Server | 0.610 | 0.994 |
| Point-winner macro-F1 | 0.478 | 0.704 |
| Shot count exact | 0.063 | 0.700 |

- The untuned model answered almost a constant: shot count 12 for 680 of 680 clips, backhand for 674.
- QLoRA taught the format and most of the recognisable facts.

### 5.2 Test-B: final model vs previous model (evaluated once, Dec 4)

![test-B](results/figures/test_b_r1_vs_b_s42_e2.png)

| Metric (test-B 380 clips, 19 matches) | r1_e2 (previous) | **B_s42_e2 (final)** |
|---|---|---|
| **Point-winner macro-F1** | 0.627 | **0.713** |
| Point-winner accuracy | 0.674 | 0.726 |
| Server | 0.992 | 0.997 |
| End phase | 0.918 | 0.918 |
| Shot count exact / ±1 | 0.626 / 0.908 | 0.666 / 0.958 |
| Last-shot macro-F1 | 0.503 | 0.580 |
| All 5 fields correct | 0.247 | 0.303 |
| Generator v2: every stated fact correct | 0.434 | 0.511 |
| JSON parse failures | 0 | 0 |

**Statistical comparison**
- Macro-F1 difference: +0.086, match-clustered 95 % CI [0.037, 0.140].
- McNemar test: 48 : 28, p = 0.029.

**Caveats**
- One seed, one run.
- A possible exposure of at most one test-B clip on Dec 3 is recorded; nothing was changed afterwards.

**Earlier test.** The November one-shot test of r1 used a *different* 380-clip subset of the same 19 matches:
- winner accuracy 0.700 vs always-server 0.624, p = 0.003;
- results in [docs/official_test.md](docs/official_test.md).

The two test sets are not interchangeable.

### 5.3 Qwen3-VL-8B feasibility

| | 4B (fine-tuned) | 8B (zero-shot) |
|---|---|---|
| Inference memory / time per clip | 4.09 GiB / 3.94 s | 7.36 GiB / 5.57 s |
| QLoRA with the same settings (≤ 11 GiB) | yes (10.81 GiB) | **no, OOM** |

- This is a hardware test on 3 clips, not a model-size comparison.
- 4B was kept.

### 5.4 M1: one model for JSON + free commentary (negative result)

**Setup**
- A pre-registered multitask run trained on 6,226 examples: the 5-field JSON plus a 2–4 sentence commentary.

**Result**
- The commentary format was learned: no repetition, no truncation.
- **Winner accuracy fell 4.1 pp**, CI [−8.1, −0.6], McNemar p = 0.017.
- All pre-registered success criteria failed.

**Decision:** keep recognition and wording separate.

### 5.5 Full-match evaluation (Dec 4)

![Full-match winner vs baseline](results/figures/full_match_winner_vs_baseline.png)

| | ZA set 1 (development) | AF 3 sets (external, auxiliary) |
|---|---|---|
| Processing | 489 s video → 300 s | 1,446 s video → 1,303 s |
| Points processed | 33/33 | 119/119 |
| Segmentation precision / recall | 0.909 / 1.000 | 1.000 / 0.975 |
| Server / winner accuracy | 1.00 / 0.70 | 1.00 / 0.723 |
| Winner accuracy − always-server | +0.200 | **0.000** [−0.101, 0.101] |
| Winner macro-F1 − always-server | +0.337 | +0.244 [0.141, 0.340] |

- **AF and the baseline.** On AF, winner accuracy is **no better than always predicting the server**. Only macro-F1 is higher.
- **ZA is development data.** Its segmentation reference is circular.

### 5.6 Korean commentary generator (v1 → v2 → v3.1)

Input: r1 predictions on validation 340.

| Check | v1 | v2 |
|---|---|---|
| Phrases not supported by the input | 64 | 0 |
| Same player named twice in one sentence | 79.7 % | 0 % |
| All stated facts correct (vs labels) | 0.335 | 0.462 |
| Exhaustive input test | — | 9,216 combinations, 0 failures |

**Fact preservation vs factual accuracy**
- Fact preservation means the sentence says exactly what the VLM said.
- It is not factual accuracy: if the VLM gets the winner wrong, the sentence is wrong too.
- On test-B, v2 sentences were fully correct for 0.511 of points with B_s42_e2.
- A shorter policy (P1, no shot count) reaches 0.703 only by saying less. The service keeps P0.

### 5.7 Human evaluation

| Study | Design | Result |
|---|---|---|
| A (Nov 28) | v1 vs v2, 40 pairs, one AI-assisted rater (the researcher) | v2 preferred 40/40; naturalness 2.18 → 3.95 |
| B (Nov 28–29, pre-registered) | v2 vs v3.1, 108 items × 3 rater IDs | v2 higher (−0.364 for v3.1, CI [−0.481, −0.244]); **criterion not met**, Krippendorff α 0.150 |
| G2 (Dec 5, unblinded) | free-form answers, 8 clips × 5 questions, one non-expert rater, not fully blind | B_s42_e2 states facts more accurately (0.81 vs 0.58 untuned) but follows free questions less well (0.90 vs 1.20 on 0–2) |

- **What G2 does not show.** It does not show expert-level commentary.
- **Why this supports the design.** It is consistent with a model trained only on JSON, which is why wording stays rule-based.

Details: [docs/evaluation.md](docs/evaluation.md), [docs/final_model.md §5.3](docs/final_model.md).

## Shot Technique Classification

**Question.** Can a *separate* adapter learn the technique of the last shot? It is information the 5-field model does not have.

**1. Label audit**
- One reviewer judged 117 TennisVL technique labels blind, then re-reviewed the 21 disagreements.
- Rule set in advance: keep a class only if agreement is ≥ 0.8.
- **Slice was dropped** (0.70 blind, 0.75 after re-review). Its corrected labels split between groundstroke and drop shot, so it could not be merged.
- **Lob** rose from 0.50 to 0.95 after re-review and the user's confirmation; it is 0.70 if read strictly. A lob-excluded sensitivity check is reported.
- Result: **6 classes**.

![Blind label agreement](results/figures/technique_label_agreement_blind.png)

**2. Which 8 frames?** The variants are A8 (uniform), C1 (around end − 2 s, because TennisVL clips end about 2 s after the last shot), and B8 (metadata hit time, diagnostic only).

| | A8 | **C1** | B8 |
|---|---|---|---|
| Last shot captured (±0.12 s, 595 clips) | 0.30 | **0.73** | 1.00 |
| Human could identify the technique (117) | 30 % | **73 %** | 92 % |

![Frame identifiability](results/figures/technique_frame_identifiability.png)

**3. TC vs TS (pre-registered, one run)**
- **TC** is a fresh QLoRA adapter trained with the unchanged B recipe on 898 C1 clips.
- **TS** is identical except that the labels are **shuffled**. It separates learning the technique from learning the format.
- Evaluation used 240 clips (40 per class) from matches disjoint from training.

![TC/TS macro-F1](results/figures/technique_tc_ts_macro_f1.png)

| System | Input | Accuracy | Macro-F1 [95 % CI] |
|---|---|---|---|
| Untuned 4B | C1 | 0.167 | 0.048 ("smash" for all) |
| B_s42_e2 | C1 | 0.150 | 0.060 |
| TS (shuffled labels) | C1 | 0.167 | 0.048 ("volley" for all) |
| TC | A8 | 0.321 | **0.253** |
| **TC** | **C1** | **0.579** | **0.533** [0.468, 0.586] |
| TC | B8 (diagnostic) | 0.621 | 0.579 |

- **Input effect.** Changing only the input on the same TC adapter, A8 → C1 lifts macro-F1 from 0.25 to 0.53.
- **Pre-registered criteria:**

  | Criterion | Requirement | Value | Result |
  |---|---|---|---|
  | S1 | TC − best zero-shot ≥ 0.15, CI > 0 | +0.474 [0.405, 0.530] | pass |
  | S2 | TC − TS ≥ 0.15 | +0.486 | pass |
  | S3 | volley and smash recall ≥ 0.5 | 0.500 (exactly on the threshold) / 0.925 | pass |
  | S4 | every class recall > 0, parse ≥ 0.98 | min 0.10 (lob), 1.00 | pass |

| TC (C1) | Serve | Ground | Volley | Smash | Drop shot | Lob |
|---|---|---|---|---|---|---|
| Precision | 0.69 | 0.50 | 0.41 | 0.69 | 0.56 | 0.50 |
| Recall | 0.95 | 0.30 | 0.50 | 0.93 | 0.70 | **0.10** |
| F1 | 0.80 | 0.38 | 0.45 | 0.79 | 0.62 | 0.17 |

![Confusion matrices](results/figures/technique_tc_ts_confusion.png)

**Decision: research success, service NO-GO**
1. **Accuracy.** At 0.58, technique names in the commentary would be wrong about 40 % of the time. Lob is mostly predicted as volley (21/40).
2. **Input.** C1 depends on the TennisVL clip-cut rule. It was never checked on the service segmenter's output; with A8-like input TC falls to 0.25.
3. **Coverage.** There is no slice class, only one seed, and 58 % of evaluation labels are unverified.

Also, the comparison systems collapsed to one answer, which makes S1/S2 look larger than they are.

Details: [docs/shot_technique.md](docs/shot_technique.md).

## Web Application

`project/inference-web-20261201/` uses the Python standard-library HTTP server, OpenCV, and vanilla HTML/JS. It binds to 127.0.0.1.

| Feature | Implementation |
|---|---|
| Point-clip analysis | Upload (1–90 s, ≤ 200 MB) → validate → frames → model → 5 fields + v2 sentence; downloads `result.json`, `commentary.txt` |
| Full-match upload | 10 MB chunks streamed to disk, per-chunk and full SHA-256, ≤ 10 GB / 4 h, format / size / disk / session checks with specific errors (413 / 415 / 400 / 429 / 507), TTL cleanup |
| Server videos | Approved folders only, selected by opaque ID (no path input) |
| Automatic segmentation | Frame probe (HSV histogram + court score) → ZA or AF v2 rule, chosen automatically |
| Timeline | Per-point results, video seek / sync, segment edit and re-analysis, `timeline.json` |
| Speech | Browser `speechSynthesis` (not server TTS) |
| Model | B_s42_e2 loaded once, inference serialised; full-match jobs one at a time |

**Large-video verification (Dec 5, real model)**

| Step | Result |
|---|---|
| 343 MB video (679 s), chunked upload | 3.6 s, SHA-256 matched |
| Segmentation → inference → timeline | **426 s**; 51 points; **51/51 processed, 0 system failures**; 51 commentaries |
| 2 GB file | **Only the upload session was accepted (201) and then cancelled.** No 2 GB file was transferred or processed |
| 11 GB / `.txt` / 0 bytes | 413 / 415 / 400 with specific messages |
| Small clip before and after | done (15.1 s, 6.0 s) |
| Peak memory | GPU 4.5 GiB, server RSS 2.3 GiB |

- **Processing is not accuracy.** "51/51" counts processing; the accuracy of those predictions is unknown because the match has no labels.
- **No screenshots.** Captures of the service show broadcast frames whose rights are unconfirmed.

Details: [docs/web_service.md](docs/web_service.md), raw output [`results/metrics/web_large_video_verification_1205.json`](results/metrics/web_large_video_verification_1205.json).

## Engineering Challenges

| Challenge | What happened | What was done |
|---|---|---|
| **12 GB GPU** | Training 4B with 16 frames peaked near the limit; 8B could not be trained | NF4 + LoRA on the language model only, frozen vision encoder, `empty_cache` per clip, `expandable_segments`, an 11 GiB watchdog; frames capped at 16 × 640 px; stayed on 4B |
| **Label disagreement** | TennisVL technique labels: lob blind agreement 0.50, slice 0.70. TennisVL winner labels differed from descriptive annotations on 7.6 % of points | Blind human audit with a pre-set 0.8 rule; slice dropped; lob kept with a sensitivity check; S2 label-cleaning run in November |
| **Class collapse and bias** | Untuned 4B: constant answers. r1: predicted "server wins" 79 % of the time (true 67 %). Backhand never predicted by A_e2 and B_e1, over-predicted by B_e2. Zero-shot technique: one class for all 240 | Macro-F1 as the selection metric (not accuracy); always-server baselines everywhere; a shuffled-label control (TS) to tell format learning from content learning |
| **Frame sampling** | With uniform 8 frames the shot itself was missing in 70 % of clips | Measured capture rate and human identifiability per method; C1 for technique; the technique adapter kept separate from the 5-field model |
| **`ImportError` on full matches** | After any point inference, every full-match job failed: `cannot import name 'court_score' from 'extract_frames'`. First reported as "files over 200 MB fail" | Root cause: two modules named `extract_frames.py`; model loading put the TennisVL scripts folder first on `sys.path`. Size was irrelevant: a 79 MB file failed too. Fix: load the intended file by path (one function in `match_analysis.py`); verified by reproducing the failing order with a 343 MB video ([details](docs/web_service.md#3-bug-fix-importerror-on-full-match-analysis-dec-5)) |

Full list of problems and fixes: [docs/research/failures_and_fixes.md](docs/research/failures_and_fixes.md).

## Limitations and Future Work

**Limitations**
- **Point winner and shot count.**
  - test-B winner accuracy is 0.726.
  - On AF, accuracy equals the always-server baseline.
  - ZA shot count is 0.21.
  - All test players also appear in training.
- **Technique recognition.** Groundstroke recall is 0.30, lob 0.10, and there is no slice class. The TC model is **not used by the service**.
- **Generalisation.**
  - Segmentation is validated on two broadcasts.
  - One seed per model; a second seed of the same recipe missed the selection rule.
- **Not real-time.**
  - A 679 s video takes about 426 s after upload.
  - Speech is browser TTS.
  - There is no transcoding, because ffmpeg is not installed.
  - The largest file processed end to end was 343 MB.
- **Human evaluation.** One rater for A and G2. Low agreement in B.

Full list: [docs/limitations.md](docs/limitations.md).

**Future work**
1. Player- and broadcast-disjoint evaluation, more seeds.
2. Check whether the service segmenter preserves the "end − 2 s" timing; only then consider exposing high-precision techniques (serve, smash).
3. Combine scoreboard OCR or ball tracking with the VLM for the point winner.
4. Independent, expert raters for commentary quality.
5. A streaming pipeline. So far only post-match processing exists.

## Tech Stack

| Area | Used |
|---|---|
| Model and training | Qwen3-VL-4B-Instruct; PyTorch 2.14.1 (CUDA 12.6), Transformers 5.22.2, PEFT 0.21.3 (LoRA), bitsandbytes 0.50.2 (NF4), Accelerate 1.15.0 |
| Video and data | OpenCV, NumPy, Python standard library (`json`, `csv`, `hashlib`, `statistics`) |
| Statistics and figures | match-clustered bootstrap, exact McNemar (own code), Matplotlib |
| Web | Python `http.server` (`ThreadingHTTPServer`), vanilla HTML / CSS / JavaScript, Web Speech API (`speechSynthesis`) |
| Hardware | one NVIDIA RTX 4070 12 GB (Ubuntu server); Phase 1 on an RTX 4060 8 GB laptop |
| Side experiments (not in the final system) | RapidOCR (scoreboard), MediaPipe / YOLO (pose) in separate environments |

## Installation and Usage

```bash
conda create -n tennis-vlm python=3.11 -y && conda activate tennis-vlm
# install a CUDA build of torch/torchvision that matches your driver first (cu126 was used), then:
pip install -r requirements.txt
```

**Requirements**
- **GPU.** Training and VLM inference need an NVIDIA GPU with about 12 GB.
- **CPU only.** The generator, statistics and figures need only a CPU.
- **Not included.** No data, adapters or videos are in this repository.

**CPU checks that run from this repository** (re-run for this update; see [Verification](#verification-of-this-update)):

```bash
python project/experiments/tennisvl-commentary-bridge-v2-20261128/test_bridge_v2.py   # v2, 9,216 input combinations
python project/experiments/commentary-bridge-tvl-20261128/test_bridge.py              # v1 unit tests
```

```python
# CPU: generate one sentence from five fields
import sys; sys.path.insert(0, "project/experiments/tennisvl-commentary-bridge-v2-20261128")
import bridge_v2
r = bridge_v2.bridge_v2({"server": "아래쪽", "point_winner": "위쪽", "rally_count": 7,
                         "serve_or_rally": "랠리 종료",
                         "players": {"위쪽": "Player A 선수", "아래쪽": "Player B 선수"}}, seed_key="demo")
print(r["text"])   # Player B 선수의 서브로 시작된 7구 랠리, 마지막에 Player A 선수가 포인트를 가져갑니다.
```

**GPU pipeline and web service, as run on the research server.** They need the TennisVL data, a trained adapter and the original folder layout. Set `TENNIS_WORKSPACE`; see [docs/reproducibility.md](docs/reproducibility.md).

```bash
# training B (wraps the unchanged r1 train.py; data preparation in B/scripts/prepare_B.py)
cd project/experiments/addl-research-20261201/B
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -I -B scripts/run.py train --tag B_s42 --epochs 2 --sampler natural --seed 42

# web service (config: backend "qwen" + adapter path, or backend "mock" for a UI-only run without GPU)
cd project/inference-web-20261201
python -I -B infer_server.py --config config_final_test.json     # then open http://127.0.0.1:<port>/
```

- `config_final_test.json` is the configuration used on Dec 4 (paths replaced by `$TENNIS_WORKSPACE`). Edit `adapter`, `jobs_dir` and `port` for your machine.
- These commands were **not** re-run for this repository update (no GPU use).

## Repository Structure

```
tennis-ai-commentary/
├── README.md / README.ko.md
├── requirements.txt
├── configs/                      # November run configs (r1, S2, balanced_pw, endfocus, smoke, official test)
├── project/                      # code copied from the original project root (dated folder names kept so imports work)
│   ├── experiments/              # dated experiment folders (code only)
│   │   ├── tennisvl-qlora-20261128/          # train.py / evaluate.py used by r1, B and TC
│   │   ├── tennisvl-commentary-bridge-v2-20261128/   # generator v2 (final)
│   │   ├── addl-research-20261201/           # Dec: protocol, scaling, selection, test-B, M1, technique audit, TC/TS, service checks
│   │   └── qwen8b-prep-20261202/             # Dec: 8B feasibility
│   ├── inference-web-20261201/   # Dec: web service (server, upload, segmentation, timeline, UI, tests)
│   ├── semiauto-commentary/      # labelling and review web system
│   └── service-demo-*/, match-*/, rally-*/, comparisons/, backups/, thesis-final-results-20261129/
├── prior-work/                   # Phase 1–2: Windows Qwen3-VL-2B project, 4B inference, video audit
├── results/
│   ├── metrics/                  # aggregated metrics (no clip-level labels, no rater memos)
│   ├── figures/                  # README figures
│   └── make_figures.py
├── docs/
│   ├── final_model.md            # Dec: data scaling, selection, test-B, 8B, M1, G2, full-match evaluation
│   ├── shot_technique.md         # Dec: label audit, frame sampling, TC/TS, S1–S4, NO-GO
│   ├── web_service.md            # Dec: service structure, verification, ImportError fix
│   ├── architecture.md, evaluation.md, official_test.md, limitations.md, reproducibility.md, code_index.md, ai_assistance.md
│   └── research/                 # timeline, datasets, labelling, experiments, failures, decisions, model selection
└── tests/run_cpu_checks.sh       # CPU-only checks
```

[docs/code_index.md](docs/code_index.md) maps each functional area to its files.

## Research Timeline

| Date (2026, KST) | Milestone |
|---|---|
| Nov 13–15 | Windows: Qwen3-VL-2B QLoRA on forehand clips |
| Nov 17 | Server (RTX 4070 12 GB), Qwen3-VL-4B NF4 inference |
| Nov 19 | Topic changed to match commentary |
| Nov 20–26 | Own data: 18 → 46 points, ZA 80, AF 128 (122 frozen); first QLoRA runs; server-win bias found |
| Nov 27–28 | TennisVL QLoRA r1 and variants; generator v1 → v2 → v3.1; human evaluations A and B |
| Nov 29 | r1 + v2 fixed; official test 380 run once |
| Dec 1 | Evaluation protocol fixed, test-B sealed; inference web service with chunked upload |
| Dec 2–3 | Data scaling (A / B / D, two seeds), 8B feasibility |
| **Dec 4** | **B_s42_e2 approved; test-B run once (MF1 0.627 → 0.713)**; M1 negative; full-match evaluation ZA / AF |
| Dec 5 | Technique audit (117 + 21), TC/TS experiment (S1–S4 passed, service NO-GO), G2 unblinding, ImportError fix and 343 MB verification |

- **Dates come from logs, not Git.** The research was versioned in dated folders with SHA-256 manifests. Commit dates in this repository are not research dates.
- **Full chronology:** [docs/research/timeline.md](docs/research/timeline.md).

## References

1. Z. Liu et al. *TennisExpert: Towards Expert-Level Analytical Sports Video Understanding.* arXiv:2603.13397, 2026. TennisVL dataset (training and test data of this project).
2. Qwen Team. *Qwen3-VL Technical Report.* arXiv:2511.21631, 2025. Base model.
3. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023, arXiv:2305.14314.
4. E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022, arXiv:2106.09685.
5. H. Mkhallati, A. Cioppa, S. Giancola, B. Ghanem, M. Van Droogenbroeck. *SoccerNet-Caption: Dense Video Captioning for Soccer Broadcasts Commentaries.* arXiv:2304.04565, 2023. Related work.
6. J. Rao, H. Wu, C. Liu, Y. Wang, W. Xie. *MatchTime: Towards Automatic Soccer Game Commentary Generation.* arXiv:2406.18530, 2024. Related work.

This project does not compare its numbers with the TennisExpert paper: the task (5-field extraction) and the splits differ.

## Data and Model License

- **No data or weights in this repository.** It contains no videos, frames, labels, TennisVL files, LoRA adapters or model weights.
- **TennisVL.**
  - The paper's appendix states academic-research use only.
  - No formal licence file was found, and the rights to the broadcast video are not stated.
  - Obtain the data from its authors under their terms.
- **Broadcast footage** used for the own data (ZA, AF, M01–M04) is third-party material. It is not redistributed, and **screenshots containing it are not included**.
- **Qwen3-VL** weights are subject to their own licence on the model hub.
- **Code licence: not yet chosen.** Until a `LICENSE` file is added, no licence is granted.

## Acknowledgements

- **Models, libraries and data.** Qwen3-VL (Qwen team); Hugging Face Transformers, PEFT, bitsandbytes and Accelerate; the TennisVL / TennisExpert authors.
- **AI coding assistants.**
  - Much of the code was written with OpenAI Codex (Nov 17–21) and Claude Code (Nov 21 – Dec 5) under the author's direction.
  - The author made all research decisions, labelling, approvals and final choices.
  - See [docs/ai_assistance.md](docs/ai_assistance.md).
- **Context.** Undergraduate LLM course project.

### Verification of this update

Run on the research server on Dec 5, 2026, CPU only:

| Check | Result |
|---|---|
| Python syntax of all `.py` files | 421 files, 0 errors |
| Generator v1 unit tests | 11/11 OK |
| Generator v2 exhaustive test | ALL PASS, 0 failures, 36 templates |
| Generator v3 exhaustive test | ALL PASS |
| Secret / path / account-ID scan of added files | 0 hits (relative `data/` paths only) |

Not re-run: GPU training, inference and the web service. Their results come from the December run logs and the files in `results/metrics/`.

### Post-presentation documentation update (2026-12-10)

- Added the design rationale for not training on commentary:
  - this README, *Dataset*;
  - [dataset_history.md §6](docs/research/dataset_history.md#6-why-the-english-reference-commentary-was-not-a-training-target);
  - [final_model.md §5.2 note and §7](docs/final_model.md#7-design-rationale-recognition-first-rule-based-wording).
- Documentation only:
  - no code, data, model or reported number was changed;
  - no training, inference or GPU run was done.
- The cited facts were checked against the research records and the training code on the research server.
