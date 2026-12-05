# Limitations

## Results

1. **Point winner.**
   - On validation, r1 epoch 2 is 0.712 against 0.671 for always-server: +4.1 pp, p = 0.12, not significant.
   - On the official test subset it is 0.700 against 0.624: +7.6 pp, p = 0.003, significant. The difference comes mostly from the lower baseline on the test.
   - The model over-predicts server wins (0.794 vs 0.671). On 1–2-shot points it is no better than the baseline, and it got 0 of 8 double faults right.
2. **Limited test.**
   - The validation split was reused for model selection, so validation numbers are optimistic.
   - The official test was run once, on a **380-point subset** of the official test split (19 matches, 20 points each), not on the whole split, and with one training seed.
   - On grass courts (4 Wimbledon matches) winner accuracy was only 0.538.
3. **Players overlap.** All 21 test players and 27 of the 29 validation players also appear in training, so generalisation to unseen players is untested.
4. **One seed.** Every model was trained once, with seed 42, so seed variance is unknown.
5. **Forehand/backhand fails.** Backhand was never predicted. **Point-ending cause** (ace, out, net) is not an output at all.
6. **What QLoRA actually learned.** Part of the gain over the untuned model is format learning (the untuned model produced out-of-schema strings). The format part cannot be separated from real visual understanding with the experiments done.
7. **Label noise.** There is a 5.3 % score-transition inconsistency in TennisVL labels, 7 suspicious validation labels and 12 suspicious items in evaluation B. No systematic relabelling was done.

## Commentary

8. **Fact preservation is not accuracy.** It shows the sentence matches the VLM output; whenever the VLM is wrong, the commentary is wrong too.
9. **The separate commentary QLoRA was not connected.** It requires `finish_type`, which the final VLM does not output, so the final system has no LLM-generated wording.

## Human evaluation

10. **Evaluation A** had one rater (the researcher), used AI assistance of unknown scope, and was used during development.
11. **Evaluation B.**
    - Agreement was low (α 0.150, κ 0.003), and the pre-registered criterion was not met.
    - The three rater IDs worked on one machine at mostly sequential times, and their memos are similar in style.
    - **Whether they are independent people, and whether no AI was used, cannot be verified from the logs.** It is described here as "a pre-registered blind evaluation with three rater IDs".

## System

12. **No real-time pipeline.**
    - The 8771 demo shows stored predictions and uses generator **v1**, not the final v2.
    - Only per-clip inference time is known (≈ 1.5–1.75 s in the evaluation logs). Point segmentation and frame extraction were not timed.
13. **Demos need private data.** Both demos bind to 127.0.0.1 and need data files that are not in this repository.

## Comparisons not made

14. No Gemini or other VLM comparison.
15. The GPT API comparison failed (5/5 credit errors), so there is no result.
16. 2B vs 4B was never compared on the same data, and QLoRA vs LoRA / full fine-tuning was not tested.
17. **The Phase 1 2B results are not evidence of general improvement.**
    - They use 3 test clips, all from one source video, scored once by Codex.
    - The scores went from 2.67 to 4.33 out of 12, and the contact hallucination remained.

## Data, licence, provenance

18. **Licences unconfirmed.**
    - The TennisVL terms of use and redistribution were **not confirmed**. One internal README calls it "academic research only"; no source document for that was found.
    - The broadcast footage used for the own datasets is third-party material.
19. **History.**
    - There was no Git history during the research; dates were reconstructed from logs.
    - Windows-only steps (clip cutting, the Excel editing behind `gold-final`) have no code or logs on the server.
20. **AI assistants wrote much of the code.** See [ai_assistance.md](ai_assistance.md).

## December 2026 additions

- **Test-B scope.** It covers new clips from the same 19 matches, evaluated once with one seed. It is not new players or new matches. Possible exposure of at most 1 clip is recorded.
- **Seed stability.** Seed 43 of the same B recipe missed the selection threshold. Model choice is sensitive to seed.
- **Real matches.**
  - AF winner accuracy equals the always-server baseline (0.723); only macro-F1 is higher.
  - ZA shot count is 0.21.
  - Segmentation is validated on two broadcasts only.
- **Technique model (TC).** Accuracy is 0.58, with groundstroke recall 0.30 and lob recall 0.10. There is no slice class, 58 % of evaluation labels are unverified, and there is one reviewer. It is not in the service.
- **Human ratings (G2).** One non-expert rater, 8 clips, not fully blind.
- **Service.**
  - Processing is post-match, not live.
  - Speech is browser TTS.
  - There is no transcoding, because ffmpeg is not installed.
  - 2 GB uploads were only accepted at session creation. The largest file processed end to end was 343 MB.
