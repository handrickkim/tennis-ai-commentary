# Model Selection

## Final configuration

**Current (Dec 4, 2026): VLM B_s42_e2** (QLoRA, same recipe as r1, 6,442 TennisVL clips), with **Korean rule-based generator v2 (P0)**. It was selected by a rule fixed before training. See [../final_model.md](../final_model.md).

**November (Nov 29): VLM Qwen3-VL-4B-Instruct + QLoRA r1, epoch 2**, with **Korean rule-based generator v2**. The rest of this page documents that selection.

The demo on port 8771 still uses stored r1 epoch 2 predictions with **generator v1**. That is a demo, not the final research configuration.

## Candidates compared on TennisVL validation 340

| System | Winner acc. | Winner macro-F1 | Receiver-win recall | Predicted server-win rate (true 0.671) | Notes |
|---|---|---|---|---|---|
| r1 epoch 1 | 0.694 | 0.613 | 0.357 | 0.788 | McNemar vs r1 epoch 2: 25 : 31, p = 0.50 |
| **r1 epoch 2** | **0.712** | 0.632 | 0.375 | 0.794 | Kept |
| balanced_pw epoch 2 | 0.603 | 0.577 | — | 0.579 | Less bias but much lower accuracy |
| endfocus epoch 2 | 0.697 | — | — | — | Not better than r1 |
| S2 epoch 1 | 0.644 | 0.594 | 0.446 | 0.679 | McNemar vs r1 epoch 2: 49 : 72, p = 0.045 (worse) |
| **S2 epoch 2** | **0.712** | **0.669** | **0.536** | 0.688 | Kept as a comparison model |
| E0 dense frames (no training) | 0.697 | 0.640 | 0.455 | 0.727 | Not significant vs r1 |
| Always server | 0.671 | 0.401 | 0.000 | 1.000 | Baseline |

## r1 epoch 2 vs always-server

- **Accuracy:** +4.1 pp. Exact McNemar 42 : 28, **p = 0.12**; match-clustered bootstrap 95 % CI [−0.6, +9.1] pp. **Not significant.**
- **Macro-F1:** 0.632 vs 0.401, a difference of +0.231. r1 does identify some receiver wins, which the baseline never does.
- **What to say:** the model learned the output format and the server well. **Its point-winner accuracy has not been shown to beat the trivial baseline.**

## r1 epoch 2 vs S2 epoch 2

| | r1 e2 | S2 e2 | S2 − r1 |
|---|---|---|---|
| Accuracy | 0.712 | 0.712 | 0.000 [−0.047, +0.047]; McNemar 32 : 32, p = 1.00 |
| Macro-F1 | 0.632 | 0.669 | +0.037 [−0.020, +0.094] |
| Receiver-win recall | 0.375 | 0.536 | **+0.161 [+0.069, +0.254]** |
| Server-win recall | 0.877 | 0.798 | — |
| Double faults correct | 0/8 | 4/8 | — |
| Points of 5+ shots | 0.582 | 0.610 | McNemar 15 : 11, p = 0.56 |
| Critical winner errors after commentary (v1) | 98 | 98 | Same count, different direction |

**Why r1 was kept** (recorded at the time as "keep r1 epoch 2, S2 epoch 2 as comparison"):
1. The primary metric, winner accuracy, is identical, and the macro-F1 CI includes 0.
2. S2 changes the **direction** of errors rather than their number: of the 32 points only r1 gets right, 26 are server wins.
3. Validation 340 was reused for selection, so there is no independent evidence to confirm a small difference.

S2 is **better on receiver wins and closer to the true class balance**. Choosing r1 was a conservative choice of the existing baseline, **not proof that r1 is the best model**. Settling it would need the reserved test split, several seeds, and a clean validation set.

## Official test confirmation (after the decision)

The decision above was made before the test was run, and the test result was not used to re-select anything. On the 380-point official test subset, r1 epoch 2 reached winner accuracy 0.700 against 0.624 for always-server (+7.6 pp, McNemar p = 0.003, match-clustered CI [+2.4, +12.6] pp), with receiver-win recall 0.420. S2 was **not** run on the test, so the r1-vs-S2 question stays open. See [../official_test.md](../official_test.md).

## Earlier choices

- **Qwen3-VL-2B → 4B.** The move was about fitting a larger model on a 12 GB GPU. There was no 2B-vs-4B comparison on the same data, so "4B is better" is not claimed.
- **F42** was the best own-data model and was evaluated on validation 340 as a comparison: winner 0.594, below always-server.
- **External models.**
  - No Gemini or other VLM was compared.
  - A GPT API comparison on 5 AF points failed: all 5 calls returned `credit_balance_exhausted`, so no predictions exist.
