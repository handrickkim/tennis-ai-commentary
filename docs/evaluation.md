# Evaluation

All aggregated numbers are in [`results/metrics/`](../results/metrics). Each claim below names its source file.

## Scope

| Data | n | Used for | Independent? |
|---|---|---|---|
| TennisVL validation | 340 clips, 17 matches | Every VLM number below; also model selection and generator development | **No.** It was reused, so results are optimistic. |
| TennisVL official test subset | 380 points, 19 matches | One-shot evaluation of the frozen final model (2026-11-29), see [official_test.md](official_test.md) | Yes (no clip, match or video overlap); all players also appear in training |
| AF (own) | 122 | One-shot evaluation of own-data models (before TennisVL) | Yes, for those models; never used for training |
| TennisVL train subset | 108 | Human evaluation B (wording only; gold labels as input) | Not a VLM test |

The official-test results (winner 0.700 vs always-server 0.624, p = 0.003) are reported in [official_test.md](official_test.md). The sections below are the development (validation) results.

## Metric definitions

- **Point-winner accuracy**: share of clips where the predicted winner (top or bottom) equals the label.
- **Point-winner macro-F1**: the mean of the F1 scores for the two classes, *server wins* and *receiver wins*. It rewards finding receiver wins, which the always-server baseline never does.
- **Receiver-win recall**: correct among the 112 receiver-won points.
- **End phase**: *serve phase* (ace, double fault, return error) vs *rally phase*. It is **not** the point-ending cause.
- **Shot count exact / ±1**: shots including the serve, with 12 meaning 12 or more.
- **Fact preservation**: the sentence, re-read by a parser, states the same server, winner and shot count as its input. **It says nothing about whether those facts are true.**

## VLM results (`vlm_val340_all_systems.csv`, `tennisvl_val340_summary_*.json`)

See the README table and `results/figures/model_comparison_val340.png`.

**Statistical tests** (`vlm_val340_recomputed_stats.json`, `point_winner_final_compare.json`)

| Comparison | Accuracy difference | Test |
|---|---|---|
| r1 e2 vs always-server | +4.1 pp | McNemar 42 : 28, **p = 0.12**; match-cluster bootstrap 95 % CI [−0.6, +9.1] pp |
| S2 e2 vs always-server | +4.1 pp | McNemar 60 : 46, p = 0.21; CI [−1.8, +10.0] pp |
| S2 e2 vs r1 e2 | 0.000 [−0.047, +0.047] | McNemar 32 : 32, p = 1.00 |
| r1 e1 vs r1 e2 | — | McNemar 25 : 31, p = 0.50 |
| S2 e1 vs r1 e2 | −6.8 pp | McNemar 49 : 72, p = 0.045 |
| E0 dense vs r1 e2 | — | p = 0.60 |

**Accuracy vs macro-F1.** r1 improves macro-F1 over always-server (0.632 vs 0.401), but its accuracy gain is not significant. Report the two separately.

**Error analysis**

Point-winner accuracy by rally length:

| Rally length | n | r1 e2 | Always server | Receiver-win recall |
|---|---|---|---|---|
| 1–2 shots | 111 | 0.874 | 0.883 | 0.077 (1/13) |
| 3–4 shots | 88 | 0.716 | 0.591 | 0.528 |
| 5+ shots | 141 | 0.582 | 0.553 | 0.349 |

Further findings:
- **Double faults:** r1 got 0 of 8 right; S2 got 4 of 8.
- **Error direction:** of r1's errors, 70 of 98 were receiver wins called as server wins.
- **Last shot:** r1 never predicted a backhand (forehand 300, serve 40).
- **Label noise:** 7 validation labels may be wrong. A sensitivity analysis with assumed corrections exists, but the official numbers use the original labels.

## Commentary generator (development checks, `bridge_v1_vs_v2_dev_compare.json`, `bridge_v2_exhaustive_test.json`)

The input is r1 epoch 2 predictions on validation 340. These checks were used while designing the generator, so they are **not** an independent comparison.

| | v1 | v2 | v3 | v3.1 |
|---|---|---|---|---|
| Fact preservation | 340/340 | 340/340 | 340/340 | 340/340 |
| Exhaustive test (check failures) | — | 9,216 combinations, 0 | 18,432 combinations, 0 | 18,432 combinations, 0 |
| Unsupported phrases | 64 | 0 | 0 | 0 |
| End phase stated correctly (vs labels) | 0.806 | 0.965 | — | — |
| All stated facts correct (vs labels) | 0.335 | 0.462 | — | — |
| Winner stated correctly (vs labels) | 0.712 | 0.712 | 0.712 | 0.712 |
| Same player named twice | 79.7 % | 0 | 0 | 0 |
| Templates used / most common share | 5 / 61.2 % | 21 / 12.1 % | 24 / 9.7 % | — |

## Human evaluation

Evaluations A and B differ in raters, inputs, data and versions. **Their numbers must not be combined or compared.**

### A — v1 vs v2 (development)

| Item | Value |
|---|---|
| Design | 40 pairs stratified from validation 340; input = r1 e2 predictions (errors included) |
| Rater | **1 (the researcher)** |
| AI assistance | **Yes.** The record says the evaluation was done "with AI evaluation assistance", and many memos read as AI-assisted. Whether the assistance reached the scores or only the memos is not recorded. |
| Result | v2 preferred 40/40 (sign test p = 1.8 × 10⁻¹²); naturalness 2.18 → 3.95 (+1.78 [1.65, 1.90]); broadcast suitability 2.18 → 3.93 |
| Limits | Weak blinding (v1 had one fixed template); scores clustered at 2 or 4; the two scales agreed on 79 of 80 ratings; used to design v3, so not independent evidence for v3/v3.1 |

### B — v2 vs v3.1 (pre-registered, blind)

| Item | Value |
|---|---|
| Design | 108 items (83 matches, 12 strata × 9) from the **TennisVL training split**, gold labels as input; 2 stages per item; local server on 127.0.0.1 |
| Raters | **3 rater IDs (R1, R2, R3).** A consent checkbox stated "no AI tool help". Sessions ran on the same machine and were mostly sequential: R1 Nov 28 06:52–21:32, R2 21:35–00:44, R3 Nov 29 01:10–02:55. Memos written for the same item are noticeably similar (character 3-gram Jaccard median 0.30–0.32, against 0.07–0.09 for different items). **The logs cannot establish that these are three independent people or that no AI was used.** |
| Naturalness (primary) | v2 4.565, v3.1 4.201; difference **−0.364 [−0.481, −0.244]** (item bootstrap, B = 20,000) |
| Broadcast suitability | −0.361 [−0.481, −0.238]; identical to naturalness in 647 of 648 ratings |
| Preference (324 responses) | v2 172, v3.1 67, ties 85 |
| Misleading expression | v2 24.7 %, v3.1 26.2 % (+1.5 pp, [−0.3, +3.4]) |
| Agreement | Krippendorff α (naturalness) **0.150**; Fleiss κ (preference) **0.003** |
| Pre-registered criteria | CI lower bound > 0: **not met**; α ≥ 0.4: **not met** |
| Verdict | "No difference confirmed by the pre-registered criteria." The v3.1 improvement hypothesis was not supported, and the observed direction favours v2. |

Per rater ID, the naturalness difference is R1 +0.009, R2 −0.241 and R3 −0.861 (`human_eval_B_per_rater_id.csv`).

**Data-quality notes**
- A UI bug caused duplicate saves for R1 in stage 1: 13,116 duplicate POSTs across 32 items. It was fixed in Amendment 001.
- One R1 score was changed after the corresponding video became viewable. The main analysis uses the first save; using the final saves gives −0.361, and excluding the item gives −0.364.

## External comparisons

- No Gemini or other VLM baseline was run.
- A GPT API comparison on 5 AF points was attempted on Nov 26. **All 5 calls failed** with `credit_balance_exhausted`, so no predictions exist.
