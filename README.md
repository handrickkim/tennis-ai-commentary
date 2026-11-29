# Tennis AI Commentary

**Multimodal tennis video understanding and Korean commentary generation using Qwen3-VL, QLoRA, and structured rule-based generation.**

[한국어 README](README.ko.md)

This repository is the research record of an undergraduate LLM course final project (November 2026), turned into a portfolio. It contains the code that was actually run, the aggregated results, and a timeline of the work rebuilt from logs. It does **not** contain videos, labels, or model weights (see [Data and Model License](#18-data-and-model-license)).

| | |
|---|---|
| **Problem** | Given a short broadcast clip of one tennis point, produce a factual Korean play-by-play sentence. |
| **Approach** | A fine-tuned vision-language model extracts five structured facts. A deterministic Korean generator then writes the sentence and checks it against those facts. |
| **Model** | Qwen3-VL-4B-Instruct, QLoRA (NF4, LoRA r16) on one RTX 4070 12 GB. Trained on 3,113 TennisVL point clips. |
| **Final research configuration** | VLM **r1 epoch 2** + **rule-based generator v2** |
| **Headline result** | On the 340-clip validation split, server identification is 0.997 and end phase is 0.965. Point-winner accuracy is 0.712, but that is **not significantly better than always predicting the server (0.671, p = 0.12)**. |
| **Status** | Research prototype. There is no real-time video commentary. The official test split was never evaluated. |

---

## 1. Project Overview

The system answers five questions about each point clip:

| Field | Values |
|---|---|
| `server` | top / bottom player (screen position) |
| `point_winner` | top / bottom player |
| `shot_count` | shots including serve, capped at 12 |
| `last_shot` | serve / forehand / backhand |
| `end_phase` | serve phase (ace, double fault, return error) or rally phase |

It then turns the answers into one Korean commentary sentence with a template generator, for example:

```
Player B 선수의 서브로 시작된 7구 랠리, 마지막에 Player A 선수가 포인트를 가져갑니다.
```

This sentence is real output of `bridge_v2` for the input `server=bottom, winner=top, shots=7, end=rally`; the [Usage](#13-usage) section shows how to reproduce it.

## 2. Motivation

The project began as free-form video description: a fine-tuned VLM describing a forehand swing. That approach kept producing confident errors:
- the model claimed racket–ball contact when the impact was not visible;
- it repeated itself;
- it mixed in Chinese characters;
- it got player positions wrong.

Once the goal changed to match commentary, a wrong fact became the main risk: who served, who won the point. The design therefore separates *recognition* (a VLM trained to output a small, checkable JSON) from *wording* (a generator that cannot invent facts, and that rewrites or refuses a sentence that does not match its input).

## 3. Key Contributions

- **End-to-end pipeline on a 12 GB GPU.**
  - Point clip → variable frame sampling (8/12/16 frames, longest side ≤ 640 px) → QLoRA Qwen3-VL-4B → 5-field JSON → Korean sentence with a fact-preservation check.
  - QLoRA setup: 252 LoRA modules in the language model, frozen vision encoder, about 3.1 h per 2-epoch run.
- **Own annotation tools and datasets.**
  - A semi-automatic web review and labelling system.
  - Match datasets built with it: 18 → 46 points, Zverev–Alcaraz (ZA) 80 points, and Alcaraz–Fritz (AF) 128 points, of which 122 were frozen for one-shot evaluation.
- **Systematic, honestly reported experiments.**
  - 53 documented experiment entries: 51 in the server inventory plus 2 that exist only on the Windows laptop.
  - 16 of them are training entries (14 on the server, 2 on Windows).
  - Several negative results: winner-balanced sampling, end-focused frames, label cleaning and dense frame sampling all failed to remove the server-win bias.
- **Verified Korean generator.**
  - Generator v2 has 36 templates and was tested exhaustively on 9,216 input combinations with 0 check failures.
  - In development it removed unsupported phrasing (64 → 0) and same-player repetition (79.7 % → 0 %).
- **Pre-registered human evaluation.**
  - A blind v2-vs-v3.1 study, reported with its failed pre-registered criterion and low inter-rater agreement.

## 4. System Architecture

```mermaid
flowchart LR
    A[Point clip<br/>broadcast video] --> B[Frame sampling<br/>8/12/16 frames, ≤640 px]
    B --> C[Qwen3-VL-4B-Instruct<br/>+ QLoRA adapter r1 epoch2<br/>NF4, vision encoder frozen]
    C --> D{{5-field JSON<br/>server · point_winner · shot_count<br/>last_shot · end_phase}}
    D --> E[Input validation<br/>conflicts dropped,<br/>forehand/backhand marked uncertain]
    E --> F[Rule-based generator v2<br/>36 templates, deterministic choice]
    F --> G[Fact check<br/>re-read sentence = input facts?]
    G -- pass --> H[Korean commentary]
    G -- fail --> I[Shortest safe sentence] --> H
    D -. no server or winner .-> J[Hold: no commentary]
```

- **Player names.** They come from match metadata, not from the video.
- **Point-ending cause.** Ace, out or net error is *not* among the five fields, so the generator never states one.
- **Separately trained Korean commentary QLoRA.** It needs a `finish_type` field that the final VLM does not output, so it is **not** part of the final pipeline. See [Korean Commentary Generation](#9-korean-commentary-generation).

More detail: [docs/architecture.md](docs/architecture.md).

## 5. Research Evolution

```mermaid
timeline
    title Research timeline (2026, KST)
    Nov 13–15 : Windows laptop – Qwen3-VL-2B QLoRA on 20 forehand clips (RTX 4060 8 GB)
    Nov 17–19 : Ubuntu server – Qwen3-VL-4B NF4 inference, input sweeps, video audit (Codex)
    Nov 19–21 : Pivot to match commentary – 18 match points, AI drafts, gold labels, semi-automatic web system
    Nov 21–26 : Own data – first server QLoRA, ADD 28, ZA 80, AF 128 (122 frozen), server-win bias found
    Nov 27–28 : TennisVL – QLoRA r1, balanced_pw, end-focus, S2 label cleaning, sampling studies
    Nov 28–29 : Korean generator v1 → v2 → v3 → v3.1, human evaluations A and B, final decision
```

| Phase | What happened | Outcome |
|---|---|---|
| 1. Local multimodal study | Qwen3-VL-2B QLoRA on 12/5/3 forehand clips. Validation loss 2.124 → 1.464. | Contact hallucination remained. Test n = 3 only. |
| 2. Server migration | RTX 4070 12 GB. Qwen3-VL-4B NF4 inference. 8 vs 16 frames, 320 vs 448 px. | 4B kept; no 2B-vs-4B comparison was run. |
| 3. Pivot to match commentary | 18 match points, gold labels, six prompting/pipeline evaluations, semi-automatic web tool. | Free-form generation failed (two-stage commentary 0/18) → recognition and wording separated. |
| 4. Own dataset | 18 → 46 → ZA 80 → AF 128/122. Eight QLoRA training entries on own data. | On AF the best model (88/122) did not beat always-server (89/122). |
| 5. TennisVL fine-tuning | 3,113 train / 340 val clips. r1, balanced_pw, end-focus, S2. | r1 epoch 2 kept; S2 equal in accuracy, better on receiver wins. |
| 6. Korean generator | Rule generator v1 → v2 → v3 → v3.1. Separate commentary QLoRA (not connected). | v2 kept. |
| 7. Evaluation and selection | Baselines, McNemar / bootstrap tests, error analysis, human evaluations A and B. | `r1 epoch2 + v2`. |

Full chronology: [docs/research/timeline.md](docs/research/timeline.md). Every experiment: [docs/research/experiment_history.md](docs/research/experiment_history.md).

## 6. Dataset and Annotation

| Dataset | Size | Role | Used to train the final r1? |
|---|---|---|---|
| Windows forehand clips | 20 (12/5/3) | Phase 1 forehand description | No |
| Own match points M01–M04 | 18 | Prompt and pipeline evaluation, first text QLoRA | No |
| ADD | +28 (→ 46) | Early multimodal QLoRA | No |
| ZA (Zverev–Alcaraz) | 80 | Own-data QLoRA development | **No** |
| AF (Alcaraz–Fritz) | 128 labelled, 122 frozen | One-shot independent evaluation of own-data models | **No** |
| TennisVL train | 3,113 (S2: 2,997 after cleaning) | r1 / S2 training | Yes (r1: 3,113) |
| TennisVL validation | 340 clips, 17 matches | Model selection and development evaluation | No (but reused for selection) |
| TennisVL test | 400 → 380 (one match excluded for misalignment) | Reserved for a single final run | **Never evaluated** |

- **Names.** ZA and AF are match abbreviations, not people.
- **Who labelled.** Every label saved through the project's web tool (`project/semiauto-commentary/`) records the same single reviewer ID. Who created the Windows Excel source of `gold-final` is not recorded on the server.
- **Two versions of the 18 gold points.** They are kept apart:
  - `gold-final`, uploaded 2026-11-21 02:53 from a Windows Excel file (11 reviewed, 7 pending);
  - `gold-reviewed`, created 21:06 the same day after the remaining 7 were reviewed in the web tool, including one event correction on M01_P05.

Details: [dataset history](docs/research/dataset_history.md), [labelling history](docs/research/labeling_history.md).

## 7. Model Fine-tuning

The final recipe (`configs/tennisvl_qlora_r1.json`):

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen3-VL-4B-Instruct`, revision `ebb281ec` |
| Quantisation | 4-bit NF4 (bitsandbytes), double quantisation, bf16 compute |
| LoRA | r = 16, α = 32, dropout 0.05 on q/k/v/o/gate/up/down of every language-model layer (252 modules); vision encoder frozen |
| Optimiser | AdamW, lr 1e-4, batch 1 clip × gradient accumulation 4, max grad-norm 1.0, seed 42 |
| Data | 3,113 TennisVL point clips, match-level split (0 clip or match overlap with val/test) |
| Frames | variable 8/12/16 by clip length, longest side 640 px |
| Training | 2 epochs, 1,558 optimiser steps, 11,237 s (≈ 3.1 h), peak reserved 11.59 GB on an RTX 4070 12 GB |
| Software | Python 3.11.18, torch 2.14.1+cu126, transformers 5.22.2, peft 0.21.3, bitsandbytes 0.50.2, accelerate 1.15.0 |

Variants trained with the same recipe:
- `balanced_pw`: a winner-balanced sampler.
- `endfocus`: frames weighted towards the end of the point.
- `S2`: 116 suspicious labels removed and 9 relabelled, leaving 2,997 clips.

![Training loss](results/figures/training_loss.png)

The TennisVL runs logged only training loss. Validation used the task metrics below. The right panel is the Phase 1 forehand study, a different task.

## 8. Experimental Results

All numbers come from the **TennisVL validation split (n = 340 clips, 17 matches)**. That split was also used to choose models and settings, so the figures are optimistic. **The official test split was not evaluated.**

![Model comparison](results/figures/model_comparison_val340.png)

| System | Server acc. | Point-winner acc. | Winner macro-F1 | End-phase acc. | Last-shot acc. | Shot count exact / ±1 |
|---|---|---|---|---|---|---|
| Qwen3-VL-4B, no tuning | 0.544 | 0.521 | 0.510 | 0.000¹ | 0.356 | 0.062 / 0.068 |
| F42 (own-data QLoRA) | 0.856 | 0.594 | 0.505 | 0.906 | — | — |
| **r1 epoch 2 (kept)** | **0.997** | **0.712** | 0.632 | **0.965** | 0.579 | 0.638 / 0.924 |
| balanced_pw epoch 2 | 0.997 | 0.603 | 0.577 | 0.962 | 0.603 | 0.674 / 0.968 |
| S2 epoch 2 (comparison) | 0.994 | **0.712** | **0.669** | 0.950 | 0.594 | 0.694 / 0.962 |
| Always predict server wins | — | 0.671 | 0.401 | — | — | — |

¹ The untuned model emitted end-phase strings outside the schema.

**How to read this table**
- **QLoRA gains.** QLoRA clearly taught the output format and the easier facts: server identification 0.54 → 0.997, end phase 0.00 → 0.965.
- **Point-winner accuracy vs macro-F1.**
  - Accuracy: r1 is +4.1 pp over always-server. McNemar 42 : 28, **p = 0.12**; match-clustered 95 % CI [−0.6, +9.1] pp. **Not statistically significant.**
  - Macro-F1 (0.632 vs 0.401) shows that r1 does pick out some receiver wins, which the baseline never does.
- **Server-win bias.** r1 predicts a server win 79.4 % of the time against a true rate of 67.1 %. On 1–2-shot points it is no better than the baseline (0.874 vs 0.883), and it got 0 of 8 double faults right.
- **Forehand/backhand.** Classification failed: r1 never predicted a backhand on the 340 clips, so the generator never mentions forehand or backhand.

**r1 vs S2**

![r1 vs S2](results/figures/r1_vs_s2_point_winner.png)

- **Accuracy.** S2 (cleaned training labels) matches r1 exactly: 0.712 vs 0.712, McNemar 32 : 32, p = 1.00.
- **Receiver wins.** S2 recognises receiver wins much better: recall 0.536 vs 0.375, difference +0.161, 95 % CI [+0.069, +0.254]. It also got 4 of 8 double faults right.
- **Error direction.** S2 moves errors from one direction to the other rather than removing them; translated into commentary, both models make 98 critical winner errors.
- **Why r1 was kept.** It was kept as the conservative default because it was the existing baseline and there was no clear improvement. **This is not evidence that r1 is the better model.**

More: [docs/evaluation.md](docs/evaluation.md), [docs/research/model_selection.md](docs/research/model_selection.md).

## 9. Korean Commentary Generation

Two different things were built. They should not be confused:

| | Rule-based generator (v1 → v2 → v3 → v3.1) | Korean commentary QLoRA |
|---|---|---|
| How it writes | Deterministic template choice (hash of clip id), then a re-reading check | LLM generation (Qwen3-VL-4B text + LoRA) |
| Input | the 5 VLM fields | server, winner, **finish_type** (6 classes) |
| Training data | none | 296 AI-synthesised, human-approved sentences |
| In the final system? | **v2: yes** | **No.** The TennisVL VLM does not output `finish_type`. |

**Development checks** (input: r1 epoch 2 predictions on validation 340):

| Check | v1 | v2 |
|---|---|---|
| Sentence restates the input facts (server, winner, shot count) | 340/340 | 340/340 |
| Phrase not supported by the input | 64 | 0 |
| Same player named twice in one sentence | 79.7 % | 0 % |
| End phase stated correctly (vs labels) | 0.806 | 0.965 |
| All stated facts correct (vs labels) | 0.335 | 0.462 |
| Exhaustive input test | — | 9,216 combinations, 0 failures |

- **Fact preservation vs factual accuracy.** Fact preservation means the sentence says what the VLM said. It is **not** factual accuracy: whenever the VLM gets the winner wrong, the sentence is wrong too. Winner accuracy stays 0.712 for every generator version.
- **v3 / v3.1.** They added more templates and style fixes but lost in the human evaluation below.

## 10. Human Evaluation

![Commentary evaluation](results/figures/commentary_evaluation.png)

**Evaluation A: v1 vs v2, development**
- Design:
  - 40 pairs, stratified from validation 340, with VLM predictions as input;
  - **one rater, the researcher, who used AI assistance**; the records say only "AI evaluation assistance", so its scope cannot be confirmed.
- Result: v2 was preferred in 40 of 40 pairs. Naturalness 2.18 → 3.95, difference +1.78, 95 % CI [1.65, 1.90].
- Limits: one rater, AI-assisted, weak blinding, and the scores cluster at 2 and 4.

**Evaluation B: v2 vs v3.1, pre-registered blind evaluation**
- Design:
  - 108 items × 3 rater IDs;
  - input: gold labels of 108 clips from the TennisVL *training* split, so this tests wording, not the VLM.
- Result:
  - naturalness v2 4.565 vs v3.1 4.201, difference **−0.364**, 95 % CI [−0.481, −0.244];
  - preference v2 172, v3.1 67, ties 85.
- **The pre-registered success criterion was not met**:
  - the CI lies below 0;
  - inter-rater agreement is low: Krippendorff α = 0.150 against a 0.4 target, Fleiss κ = 0.003.
- About the raters:
  - The 3 IDs worked on the same machine at mostly sequential times, and their memos are similar in style. The logs **cannot show that they are three independent people.**
  - Not using AI is supported only by a consent checkbox.
- Conclusion: the v3.1 improvement hypothesis was not supported, and **v2 was kept**.

Details: [docs/evaluation.md](docs/evaluation.md#human-evaluation).

## 11. Demo

| Demo | Port | What it really does |
|---|---|---|
| `project/service-demo-tvl-20261128/` | 8771 | Shows **stored** r1 epoch 2 predictions for validation clips and generates commentary with **generator v1** (not v2). The only live call is `POST /api/bridge`, which reruns the CPU rule generator on fields the user edits. No VLM runs in the demo. |
| `project/semiauto-commentary/` | 8765 | The labelling and review web system: point review, event correction, ZA/AF match labelling, last-shot review. |

- There is **no public demo link**. Both servers bind to `127.0.0.1` and need the private data files to start.
- The demo differs from the final research configuration (v1 vs v2), and **real-time video commentary was never implemented**.

## 12. Installation

```bash
conda create -n tennis-vlm python=3.11 -y && conda activate tennis-vlm
# install a CUDA build of torch/torchvision that matches your driver first (cu126 was used), then:
pip install -r requirements.txt
```

What each part needs:
- **Training and VLM inference**: an NVIDIA GPU with about 12 GB (an RTX 4070 12 GB was used, with peak reserved memory 11.59 GB).
- **The commentary generator, statistics and figures**: CPU only.
- **Optional extras**: the OCR and pose side experiments used separate environments. See [docs/reproducibility.md](docs/reproducibility.md).

## 13. Usage

Run from the repository root.

```bash
# CPU: run the generator self-tests (verified in this release)
python project/experiments/commentary-bridge-tvl-20261128/test_bridge.py          # v1, 11 tests
python project/experiments/tennisvl-commentary-bridge-v2-20261128/test_bridge_v2.py # v2, 9,216 combinations
python project/experiments/tennisvl-commentary-bridge-v3-20261128/test_bridge_v3.py # v3

# CPU: regenerate the README figures from results/metrics/
python results/make_figures.py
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

The GPU pipeline was run like this; it needs the TennisVL data and a GPU:

```bash
cd project/experiments/tennisvl-qlora-20261128/scripts
python prep_data.py                       # match-level split  -> data/{train,val,test}.jsonl
python download_clips.py                  # clips listed in data/download_list.txt
python extract_frames.py                  # variable16 frames  -> data/frames_variable16/
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -I -B train.py train --tag r1 --epochs 2
python evaluate.py --data tvl_val --systems base,f42,r1/epoch1,r1/epoch2
```

Some scripts expect the original server layout. Point `TENNIS_WORKSPACE` at a folder that reproduces it; see [docs/reproducibility.md](docs/reproducibility.md).

## 14. Repository Structure

```
tennis-ai-commentary/
├── README.md / README.ko.md
├── requirements.txt
├── configs/                 # run configs: TennisVL QLoRA r1, S2, balanced_pw, endfocus, smoke; Windows 2B
├── project/                 # code copied from the original project root (folder names kept so imports work)
│   ├── experiments/         # 61 dated experiment folders (code only)
│   ├── semiauto-commentary/ # review and labelling web system (+ tests)
│   ├── service-demo-tvl-20261128/, service-demo-20261128/   # demos (data not included)
│   ├── match-*/, rally-*/, comparisons/                     # match-commentary pivot (Codex era)
│   ├── backups/semiauto-commentary-20261121-054524/         # Codex original of the web system (changed files only)
│   └── thesis-final-results-20261129/scripts/
├── prior-work/              # Phase 1–2: Windows Qwen3-VL-2B project, 4B inference, video audit
├── results/
│   ├── metrics/             # aggregated metrics, loss curves (no clip-level labels)
│   ├── figures/             # README figures
│   └── make_figures.py
├── docs/                    # architecture, evaluation, limitations, reproducibility, code index, AI use
│   └── research/            # timeline, datasets, labelling, experiments, failures, decisions, model selection
└── tests/run_cpu_checks.sh  # CPU-only checks used for this release
```

The experiment folders keep their original dated names because the scripts import each other through those relative paths. [docs/code_index.md](docs/code_index.md) maps each functional area (preprocessing, labelling, training, inference, commentary, evaluation, statistics) to its files.

## 15. Limitations

- **Point-winner accuracy** is not significantly above the always-server baseline (p = 0.12), and the model is biased towards server wins.
- **Validation reuse.** The validation split was used for model selection. **The official test split (380) was never run.** 27 of the 29 validation players also appear in training.
- **Fields the system cannot report.** There is no point-ending cause (ace / out / net), and forehand/backhand is unreliable.
- **Human evaluation.**
  - Evaluation A had one AI-assisted rater.
  - In evaluation B, agreement was low (α 0.150), the pre-registered criterion was not met, and the independence of the three rater IDs is unverified.
- **No real-time pipeline.** The demo uses stored predictions and generator v1.
- **Comparisons not made.**
  - **No direct comparison with Gemini or other VLMs.**
  - A GPT API comparison was attempted, but **all 5 calls failed** (`credit_balance_exhausted`), so there is no result.
  - 2B vs 4B was never compared on the same data.
- **Untested claims about the 2B work.** The Phase 1 "improvement" (2.67 → 4.33 out of 12) rests on 3 test clips with single-pass automatic scoring and is not evidence of general improvement.
- **Single seeds.** Every model was trained with one seed (42).

Full list: [docs/limitations.md](docs/limitations.md).

## 16. Future Work

1. Run the reserved TennisVL test split (380) exactly once with r1 epoch 2 and S2 epoch 2.
2. Add the point-ending cause to the labels (with a verified annotation source) so the generator can describe it.
3. Tackle the server-win bias with player- or match-disjoint splits, temporal ball/bounce cues, and repeated seeds.
4. Repeat the human evaluation with verified independent raters and a style-controlled design.
5. Build an actual streaming pipeline (point segmentation + frame extraction + inference); only per-clip inference time (≈ 1.5–1.75 s) has been measured.

## 17. Research Timeline

| Date (2026, KST) | Milestone |
|---|---|
| Nov 13–15 | Windows: forehand clips, Qwen3-VL-2B smoke + full QLoRA (Nov 14), prompt experiments |
| Nov 17 | Server environment (RTX 4070), Qwen3-VL-4B NF4 inference and input sweep |
| Nov 19 23:39 | Topic changed from forehand analysis to match commentary |
| Nov 21 02:53 / 21:06 | 18 gold points uploaded / web review completed (`gold-reviewed`) |
| Nov 21 05:23 | Work moved from Codex to Claude Code |
| Nov 21 21:36 | First server-side tennis QLoRA (text) |
| Nov 23–24 / 25–26 | ZA 80 labelled / AF 128 labelled, 122 frozen and evaluated once |
| Nov 27 | TennisVL integration, r1 training (≈ 3.1 h), balanced_pw, end-focus, S2 |
| Nov 28 | Generator v1 → v2 → v3 → v3.1; human evaluations A and B |
| Nov 29 03:15 | Final decision: r1 epoch 2 + generator v2 |

- **No version control during the research.** There was no Git history: work was versioned in dated folders with SHA-256 manifests.
- **Dates come from logs, not commits.** This repository was first committed on 2026-11-29, and its commit dates are **not** research dates. The dates above come from logs, session records and file manifests ([timeline](docs/research/timeline.md)).

## 18. Data and Model License

- **This repository contains no data and no weights.** It holds no videos, frames, labels, TennisVL files, LoRA adapters or model weights.
- **TennisVL.** The terms of use and redistribution of the TennisVL dataset (released with the TennisExpert project) were **not confirmed**. Obtain the data from its authors under their terms.
- **Broadcast footage** used for the own-data sets (ZA, AF, M01–M04) is third-party material and is not redistributed.
- **Qwen3-VL** weights are subject to their own licence on the model hub.
- **Code licence: not yet chosen.** Until a `LICENSE` file is added, no licence is granted.

## 19. Acknowledgements

- **Models and libraries.** Qwen3-VL (Qwen team); Hugging Face transformers, PEFT, bitsandbytes and accelerate; the TennisVL / TennisExpert authors for the dataset this work trained on.
- **AI coding assistants.** Much of the code was written with OpenAI Codex (Nov 17–21) and Claude Code (Nov 21–29) under the author's direction. Research decisions, labelling and the final choices were made by the author. Details and limits are in [docs/ai_assistance.md](docs/ai_assistance.md).
- **Context.** This was an undergraduate LLM course project.
