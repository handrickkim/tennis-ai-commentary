# Experiment History

This is every experiment found in the records, each listed once.

**Sources**
- The server-side forensic inventory, which has **51 entries**; its X00 is the Windows full QLoRA.
- The Windows laptop audit, which adds **2 entries** that exist only there (W1, W2).

**How entries are counted**
- **Codex.** Its 12 tennis inference runs are already in the 51: X01 groups CX1–CX3, X02–X04 are CX4–CX6, and E01–E06 are CX7–CX12. They are not counted again.
- **Separate items.** The integrated timeline's 113 rows are source events, not experiments. A Gemini review (G00) appears in no server record and is not counted. The course assignment run on 2026-11-24 (TinyLlama SFT/DPO) is unrelated to tennis and is excluded.

**Totals**
- **54 experiment entries** (53 + the official test run T10), of which **16 are training entries**: 2 on Windows (W1 smoke, X00 full) and 14 on the server.
- Some training entries contain several runs. T01 includes an aborted run, F07 has three seeds, T02 and T06 each have two epochs.

**Column guide**
- "Code": folder under `project/experiments/` unless another path is given. "Train": whether a model was trained.
- "Kept?" records whether the result went into the final system.

Dates are 2026, KST.

## Phase 1 — Windows laptop, Qwen3-VL-2B forehand study

| ID | Date | Purpose | Train | Result | Kept? | Code |
|---|---|---|---|---|---|---|
| W1 | Nov 14 20:15 | Smoke QLoRA (2 samples, 2 updates, 91 s) | yes | Adapter saved and reloaded; responses incomplete | no | `prior-work/Tennis_VLM_Final/train.py` |
| X00 | Nov 14 20:27 | Full QLoRA, 12 train / 5 val clips, 6 epochs, 24 updates | yes | Val loss 2.124 → 1.464, 674 s, RTX 4060 Laptop 8 GB. Test 3 clips (Codex single-pass scoring): 2.67 → 4.33 out of 12; contact hallucination remained | no (prior work) | `prior-work/Tennis_VLM_Final/` |
| W2 | Nov 14 23:30 – Nov 15 01:09 | Five-stage prompts, 320/640-token limits | no | 640-token prompt A completed 0 of 3; no independent scoring for prompt B | no | `prior-work/Tennis_VLM_Final/experiments/` |

## Phase 2 — Server, Qwen3-VL-4B inference (Codex)

| ID | Date | Purpose | Train | Result | Kept? | Code |
|---|---|---|---|---|---|---|
| X01 | Nov 17 22:48–23:29 | 4B NF4 smoke, 3 forehand videos, 8/16 frames × 320/448 px sweep (CX1–CX3) | no | Peak 3,978 MiB; 8 frames · 448 px completed 3/3; 640-token truncation found | starting point for 4B | `prior-work/tennis-vlm-experiments/` |

## Phase 3 — Pivot to match commentary

| ID | Date | Purpose | Train | Result | Kept? | Code |
|---|---|---|---|---|---|---|
| X02 | Nov 19 23:41 | Base 4B on 5 practice rallies | no | Ran 5/5; repetition, Chinese characters, position errors | no | `project/rally-20261119-1uEd7X/` |
| X03 | Nov 20 00:56 | Prompt revision | no | Repetition 1 → 0, Chinese mixing 2 remained | no | `project/comparisons/prompt-20261120-uFXDPj/` |
| X04 | Nov 20 02:47 | AI analysis draft for 18 match points (118 calls) | no | No point winner could be decided; 16 segments repeated or truncated | draft only | `project/match-ai-draft-20261120-F52x4C/` |
| E01 | Nov 21 03:01 | Baseline vs improved prompt on 18 gold points (11 scorable) | no | Winner 3/11 vs 5/11; end 5/11 vs 1/11 (improved prompt collapsed to double fault) | no | `eval-20261121-9a6374022a/` |
| E02 | Nov 21 03:19 | End-focused frames | no | End 7/11, but all called "winner" | no | `endfocus-20261121-f6432a0b54/` |
| E03 | Nov 21 03:41 | Two-stage (observe → comment) | no | **Valid commentary 0/18** (empty strings) | no | `two-stage-20261121-c3974ba983/` |
| E04 | Nov 21 03:57 | Pipeline diagnosis (text / image / video) | no | JSON schema instruction caused empty commentary | — | `pipeline-diagnostic-20261121-30def8787f/` |
| E05 | Nov 21 04:15 | Natural-language output | no | No empty responses (0/2), but repetition and factual errors | no | `natural-language-20261121-1890c97123/` |
| E06 | Nov 21 04:28 | Oracle events → commentary | no | Winner 3/3 (text) and 2/3 (text + video) | led to the semi-automatic design | `oracle-events-20261121-c0ea871615/` |
| S01 | Nov 21 04:41 | Semi-automatic commentary system (rule templates) | no | Web system on port 8765 | intermediate system | `project/semiauto-commentary/` |

## Phase 4 — Own datasets and early QLoRA

| ID | Date | Purpose | Train | Result | Kept? | Code |
|---|---|---|---|---|---|---|
| F01 | Nov 21 21:36 | First server QLoRA: text events → commentary (18, 4 folds) | yes | 5 adapters | no | `finetune-20261121-d9de859ba5/` |
| F02 | Nov 22 01:23 | Multimodal smoke (train 28 → eval 18) | yes | Technically succeeded; winner and end type very low | no | `multimodal-smoke-20261122-1160ee81/` |
| F03 | Nov 22 01:45 | Multimodal events v2 (46) | yes | Not confirmed in records | no | `multimodal-events-20261122-v2/` |
| F04 | Nov 22 01:58 | Three-field "core3" model (46, 4 folds) | yes | 4 adapters | no | `multimodal-core3-20261122/` |
| D01 | Nov 22 02:37 | Variable frames and scoreboard feasibility | no | 12 of 18 clips had no scoreboard update | no | `multimodal-varframes-scoreboard-20261122/`, `scoreboard-feasibility-20261122/` |
| F05 | Nov 24 15:38 | QLoRA v3 on 124 points (44 + ZA 80), 5 match folds | yes | End type 30/98; service-winner over-prediction | no | `mm-retrain-prep-20261124/` |
| D02 | Nov 24 22:13 | End-type analysis, constrained generation | no | 87/98 agreement, below the 95 % gate → stopped | no | `finish-analysis-20261124/` |
| D03 | Nov 24 22:56 | Last-shot detection (motion, audio) | no | Human labels 24/24; false positives from frame-difference method | no | `lastshot-feasibility-20261124/`, `lastshot-eval-20261125/` |
| D04 | Nov 25 01:36 | Oracle last-shot frames (16) | no | Same service-winner skew | no | `oracle16-20261125/` |
| F06 | Nov 25 01:56 | ZA adaptation B / A-R (74 → ZA set 2, 50) | yes | B end type 27/50 (A 13, A-R 14) | F42 became the reference | `za-adapt-20261125/` |
| F07 | Nov 25 03:00 | F-type vs hierarchical H-type, seeds 42–44 | yes | H stage 1 improved (seed 42: 7 vs 0, p = 0.016) | no | `hier-finish-20261125/` |
| D05 | Nov 25 13:37 | End-type error analysis | no | Net errors read as winners (26) | — | `finish-error-20261125/` |
| V01 | Nov 26 05:03 | **AF independent evaluation** (122, once) | no | Best winner 88/122 (72.1 %) — **below always-server 89/122 (73.0 %)** | — | `af-independent-eval-20261125/eval-20261126/` |
| V02 | Nov 26 07:29 | GPT API on 5 AF points | no | **Failed: 5/5 `credit_balance_exhausted`, no predictions** | no | `af-independent-eval-20261125/gpt-api-eval-20261126/` |
| O01 | Nov 26 07:40 | Scoreboard-based winner (ZA → AF) | no | AF relaxed rule decided 72/122, all correct | auxiliary, not connected | `scoreboard-winner-za-20261126/`, `scoreboard-ocr-*` |
| O02 | Nov 27 03:22 | Server-name mapping | no | 77/80 | no (TennisVL uses metadata names) | `serve-name-20261127/` |
| C01 | Nov 27 03:31 | Video QLoRA → names → commentary QLoRA (E2) | no | Failed with three-field input | no | `commentary-e2-20261127/` |
| C02 | Nov 27 03:47 | **Korean commentary QLoRA v2** + fact checker D | yes | Fact check 50/50 (development) | **not connected** (needs `finish_type`) | `commentary-qlora-v2-prep-20261127/` |
| V03 | Nov 27 04:55 | AF commentary evaluation | no | End-to-end correct 27/122; fidelity to input 122/122 | — | `af-commentary-eval-20261127/` |
| F08 | Nov 27 05:39 | Post-end +2 s frames | yes | End accuracy 0.420 → 0.287 (worse) | no | `postend-exp1-20261127/` |
| D06 | Nov 27 06:39 | Video-dependency diagnosis, linear probes | no | Uninformative input still predicts "server wins / service winner"; probes below baseline | no | `video-dependency-diag-20261127/`, `linear-probe-*` |
| P01 | Nov 27 08:32 | Pose estimators (MediaPipe vs YOLO) | no | Detection and agreement rates only | no | `pose-compare-20261128/`, `pose-compare-yolo26-20261128/` |
| P02 | Nov 27 07:43 | Ball-tracking pilot | no | Candidates selected; not run | no | (no code kept) |

## Phase 5 — TennisVL QLoRA

| ID | Date | Purpose | Train | Result | Kept? | Code |
|---|---|---|---|---|---|---|
| T00 | Nov 27 07:55 | TennisVL integration and label mapping | no | Winner labels consistent 92.4 % | data adopted | `tennisvl-integration-20261127/` |
| T01 | Nov 27 | Smoke 40 / 40b | yes | smoke40 aborted at 11.01 GiB reserved → `empty_cache` per clip → smoke40b OK | no | `tennisvl-qlora-20261128/` |
| T02 | Nov 27 08:48 | **r1**, epochs 1–2 | yes | Epoch 2: winner 0.712 / F1 0.632, server 0.997, end phase 0.965 | **final VLM** | `tennisvl-qlora-20261128/` |
| T03 | Nov 27 14:11 | balanced_pw sampler | yes | Epoch 2 winner 0.603 | no | `tennisvl-qlora-20261128/` |
| T04 | Nov 27 16:51 | End-focused frames (ef) | yes | 0.674 / 0.697 (epochs 1 / 2) | no | `tennisvl-endfocus-20261128/` |
| T05 | Nov 27 20:45 | Label decomposition, 24 human checks (H24) | no | Agreement A–C 95.2 %; of 12 A≠C, 9 were annotation errors | — | `tennisvl-decomposed-20261128/`, `tennisvl-decomposed-h24-20261128/` |
| T06 | Nov 27 23:21 | **S2** cleaned labels (2,997), epochs 1–2 | yes | Epoch 2 winner 0.712, F1 0.669, receiver recall 0.536 | kept as comparison | `tennisvl-s2clean-20261128/` |
| T07 | Nov 27 23:28 | Visual audit, 7-label blind review | no | 28/30 judged; 27/28 matched labels; 7 val labels possibly wrong | — | `tennisvl-visual-audit-20261128/`, `tennisvl-label-review7-20261128/` |
| T08 | Nov 28 00:36 | Dense / E0 / oracle frame sampling (no training) | no | E0 0.697; oracle vs E0 not significant (p = 0.52) | no | `tennisvl-bounce-sampling-20261128/`, `tennisvl-dense-infer-20261128/` |
| T09 | Nov 28 00:54 | Error analysis, serve context, label sensitivity | no | Receiver→server errors 70/98; double faults 0/8 | — | `tennisvl-r1-error-analysis-20261128/`, `tennisvl-serve-context-20261128/`, `tennisvl-val-sensitivity-20261128/` |
| T10 | Nov 29 07:34 | **Official test subset**, 380 points, 19 matches, one run of the frozen r1 epoch 2 (+ v2 commentary) | no | Winner 0.700 vs always-server 0.624 (p = 0.003), F1 0.648, server 0.990, end phase 0.932, all 5 fields 0.297 | confirms final model | `official-test-r1-epoch2-20261129/` |

## Phase 6 — Korean commentary generator

| ID | Date | Purpose | Train | Result | Kept? | Code |
|---|---|---|---|---|---|---|
| B01 | Nov 27 08:59 | Rule generator **v1** (5 templates) | no | Preserves input facts; 64 unsupported "2-shot rally" phrases; names repeated 79.7 % | used by the 8771 demo | `commentary-bridge-tvl-20261128/` |
| B02 | Nov 28 03:18 | **v2** (36 templates, re-reading check) | no | End phase 0.965; all facts correct 0.462; exhaustive 9,216 combinations, 0 failures | **final generator** | `tennisvl-commentary-bridge-v2-20261128/` |
| B03 | Nov 28 06:08 | v3 (42 templates) | no | No "not broadcastable" template output; exhaustive 18,432, 0 failures | no | `tennisvl-commentary-bridge-v3-20261128/` |
| B04 | Nov 28 06:17 | v3.1 (40 templates) | no | Human evaluation B: −0.364 vs v2 | no | `tennisvl-commentary-bridge-v3_1-20261128/` |

## Phase 7 — Human evaluation and selection

| ID | Date | Purpose | Result | Code |
|---|---|---|---|---|
| H01 | Nov 28 03:37 | Evaluation A: v1 vs v2, 40 pairs, 1 rater (researcher), AI-assisted | v2 preferred 40/40 | `tennisvl-commentary-naturalness-review-20261128/`, `tennisvl-commentary-naturalness-analysis-20261128/`, `tennisvl-commentary-final-review-20261128/` |
| H02 | Nov 28 06:52 – Nov 29 02:56 | Evaluation B: v2 vs v3.1, pre-registered, 108 × 3 rater IDs | α 0.150; pre-registered criterion not met | `tennisvl-commentary-bridge-v3_1-20261128/independent_eval/`, `tennisvl-commentary-indep-eval-final-analysis-20261129/` |

## Code folders that are not separate entries

| Folder | Belongs to |
|---|---|
| `final-eval-20261121-476a91c9ed/` | Re-scoring the saved E01–E06 outputs against the web-reviewed 18 points on Nov 21 at 21:13, without new inference. It reuses the frozen `evaluate_outputs.py` from E01. |
| `tennisvl-commentary-eval-20261128/` | r1 vs S2 commentary scoring, the step that produced generator v2 (B02) |
| `fullmatch-zverev-alcaraz-20261123/` | Automatic point segmentation of the ZA match (data preparation) |
| `scoreboard-ocr-*`, `scoreboard-winner-af-20261126/` | Part of O01 |
| `linear-probe-temporal-20261127/` | Part of D06 |
| `tennisvl-error-review-20261128/` | Review page generator for the T09 error analysis (the generated pages are not included) |
| `tennisvl-commentary-indep-eval-final-analysis-20261129/` | Final statistics for H02 |

## Experiments that failed or did not improve

These are kept on purpose:
- **Recognition:** E01–E03, E05, F02, F05, D02, D04, F08, D06, T03, T04, T08.
- **Commentary:** C01, B03, B04.
- **External comparison:** V02, the GPT API run with no output.
- **Bias:** the server-win bias (r1 predicts a server win 0.794 of the time vs 0.671 true) was never solved.
