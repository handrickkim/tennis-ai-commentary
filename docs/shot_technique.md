# Shot Technique Classification: Label Audit and TC/TS Experiment (Dec 5, 2026)

**Question.** Can a separate adapter learn something the 5-field model does not know at all: the technique of the last shot?

**Answer: yes, partly.** The pre-registered criteria S1–S4 all passed. The absolute accuracy (0.58) is too low for the service, so **the technique model is not deployed**.

Aggregated sources:
- [`results/metrics/technique_label_audit_step2_summary.json`](../results/metrics/technique_label_audit_step2_summary.json)
- [`technique_frame_sampling_summary.json`](../results/metrics/technique_frame_sampling_summary.json)
- [`technique_tc_ts_analysis.json`](../results/metrics/technique_tc_ts_analysis.json)

Code: [`project/experiments/addl-research-20261201/technique_1205/`](../project/experiments/addl-research-20261201/technique_1205). The review web tool is in `review_web/`, and the experiment is in `tc_exp/`.

## 1. Are the TennisVL technique labels usable? Human audit of 117 items

- **Source of labels.** The technique labels come from TennisVL metadata. They had never been checked.
- **First pass (blind).** One reviewer judged 117 items from 39 matches without seeing the metadata label. The tool also showed three 8-frame strips whose sampling methods were hidden as X/Y/Z, and the reviewer rated whether each strip was enough to identify the technique (§2).
- **Second pass.** The 21 items where the reviewer disagreed with the metadata were reviewed again.
- **Rule fixed before the audit.** A technique is kept only if label agreement is ≥ 0.8.

![Blind label agreement](../results/figures/technique_label_agreement_blind.png)

*Figure: first-pass (blind) agreement only.*

| Technique | n | Blind pass | After 21-item re-review | Decision |
|---|---|---|---|---|
| Serve | 10 | 1.00 | 1.00 | keep |
| Groundstroke | 7 | 1.00 | 1.00 | keep |
| **Slice** | 20 | 0.70 | **0.75** | **drop** |
| Volley | 20 | 0.90 | 0.90 | keep |
| Smash | 20 | 1.00 | 1.00 | keep |
| Drop shot | 20 | 0.85 | 0.85 | keep |
| Lob | 20 | **0.50** | 0.95 (0.70 strict) | keep, with a sensitivity check |
| All | 117 | 0.82 | 0.91 | |

**Why 7 classes became 6**
- Slice stayed below 0.8 after re-review.
- Slice was not merged into another class. Its corrected labels split between groundstroke (3) and drop shot (2), so there was no single class to merge it into.
- Consequence: the model does not know slice, and a real slice is answered as one of the other five.

**Why lob needs a caveat**
- Five lob items were saved as "disagree" but with the corrected label "lob". The user confirmed the intended label was lob.
- Read strictly as entered, lob agreement is 0.70, which would drop it. A lob-excluded 5-class macro-F1 is therefore reported as a sensitivity check (§4).

## 2. Which frames show the shot? A8 vs C1 vs B8

All three methods use 8 frames per clip.
- **A8:** uniform over the clip.
- **C1:** around "end − 2 s". TennisVL clips are cut about 2 s after the last shot.
- **B8:** around the metadata hit time. This is diagnostic only, because the hit time was not verified.

![Identifiability](../results/figures/technique_frame_identifiability.png)

| | A8 uniform | **C1 end−2 s** | B8 hit time |
|---|---|---|---|
| Last shot within ±0.12 s captured (595 clips) | 0.30 | **0.73** | 1.00 |
| Human could identify the technique from the 8 frames (117) | 30 % | **73 %** | 92 % |

- **Cost of C1.** C1 throws away the start of the point: first-serve capture drops from 0.47 to 0.12.
- **Design consequence.** That is why technique recognition was designed as a **separate adapter**, not added to the 5-field model.

## 3. Experiment design (pre-registered, run once)

**Data**
- 898 training clips (about 150 per class) and 240 evaluation clips (40 per class).
- Training and evaluation use disjoint matches. Evaluation contains no B training clips and no val/test matches.

**The two adapters**
- **TC** is a fresh QLoRA adapter on Qwen3-VL-4B, trained with the **unchanged B recipe** (same `train.py`, r16/α32, lr 1e-4, 2 epochs, seed 42). The input is C1 frames, and the output is `{"technique": ...}`.
- **TS** is identical except that the labels are **shuffled** (same class distribution). It separates "learned the technique" from "learned the answer format".

**Comparison systems:** untuned 4B (M0) and B_s42_e2 (MB), both zero-shot, with the same prompt, the same 240 clips and the same frames.

**Success criteria (fixed before training, `PREREG_TC.md`)**

| Criterion | Requirement |
|---|---|
| S1 | TC(C1) − max(M0, MB)(C1) ≥ 0.15 and CI lower bound > 0 |
| S2 | TC(C1) − TS(C1) ≥ 0.15 |
| S3 | volley and smash recall ≥ 0.5 |
| S4 | every class recall > 0 and parse rate ≥ 0.98 |

**Resources**
- Each adapter trained in 33.7 min (450 steps, peak 7.82 GiB).
- Evaluation covered 1,920 generations in 34 min (peak 4.14 GiB).

## 4. Results

![Macro-F1](../results/figures/technique_tc_ts_macro_f1.png)

| System | Input | Accuracy | **Macro-F1** [95 % CI] | Prediction pattern |
|---|---|---|---|---|
| Untuned 4B (M0) | C1 | 0.167 | 0.048 | "smash" for all 240 |
| B_s42_e2 (MB) | C1 | 0.150 | 0.060 | 93 % "smash" |
| TS (shuffled labels) | C1 | 0.167 | 0.048 | "volley" for all 240 |
| TC | A8 | 0.321 | 0.253 | mostly "serve" (127) |
| **TC** | **C1** | **0.579** | **0.533** [0.468, 0.586] | spread over 6 classes |
| TC | B8 (diagnostic) | 0.621 | 0.579 | |

CIs are match-level bootstrap, 1,000 resamples.

**Pre-registered judgement**

| Criterion | Value | Result |
|---|---|---|
| S1 | +0.474 [0.405, 0.530] | pass |
| S2 | +0.486 [0.421, 0.539] | pass |
| S3 | volley 0.500 (exactly on the threshold), smash 0.925 | pass |
| S4 | min recall 0.10 (lob), parse 1.00 | pass |

**Input effect with the same adapter:** C1 − A8 = +0.28 [0.22, 0.34]. Seeing the moment of the shot matters more than anything else tested.

**Per class (TC, C1)**

| | Serve | Ground | Volley | Smash | Drop shot | Lob |
|---|---|---|---|---|---|---|
| Precision | 0.69 | 0.50 | 0.41 | 0.69 | 0.56 | 0.50 |
| Recall | **0.95** | 0.30 | 0.50 | **0.93** | 0.70 | **0.10** |
| F1 | 0.80 | 0.38 | 0.45 | 0.79 | 0.62 | 0.17 |

![Recall by class](../results/figures/technique_tc_recall_by_class.png)

![Confusion matrices](../results/figures/technique_tc_ts_confusion.png)

**Main confusions**
- **Lob → volley (21/40).** Eight frames around the shot may not show the ball's high arc (hypothesis, not tested).
- **Groundstroke → serve (10) and drop shot (12).**
- **Volley → smash (7).** The same confusion appeared in the human audit.

**Supplementary results (not part of the decision)**
- On the 101 human-verified evaluation clips: TC 0.467 vs 0.060 for the comparison systems.
- Without lob (5 classes): TC 0.658 vs 0.081.
- The conclusion does not depend on keeping lob.

## 5. Why it is not in the service (NO-GO)

1. **Absolute performance.** Accuracy is 0.58, groundstroke recall 0.30 and lob recall 0.10. Putting technique names into the commentary would make about 40 % of them wrong.
2. **Input not validated.** C1 relies on the TennisVL clip-cut rule ("about 2 s after the last shot"). Nobody checked whether the service's own point segmenter produces the same timing. With A8-like input, TC drops to 0.25.
3. **Coverage and stability.** Slice is missing, and only one seed was run.

**Comparison systems collapsed.** Their gap may look larger than it is: M0, MB and TS each answered almost one class. The meaningful evidence is narrower:
- TS, trained on the same format, stayed constant while TC split its answers across 6 classes;
- TC is about 3× chance (about 0.17).

**What would be needed before using it:**
- check the end−2 s rule on the service segmenter's output;
- consider exposing only high-precision classes;
- reproduce with more seeds.

**Label caveats.** 58 % of evaluation labels (139/240) are unverified metadata labels, with one reviewer.
