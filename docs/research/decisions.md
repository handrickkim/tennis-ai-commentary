# Decisions

Each decision is listed with what was recorded **at the time**. A decision marked "no record" had no contemporaneous reason written down, and no reason is invented here.

| # | Decision | When | Recorded at the time | Later interpretation |
|---|---|---|---|---|
| D1 | Tennis forehand description as the topic | Before Nov 13 | No record on the server. The Windows README describes a forehand-description VLM for an LLM course project. | — |
| D2 | Change from forehand analysis to Korean match commentary | Nov 19 23:39 | The goal change and the deadline were stated; **no reason was written**. | Forehand LoRA problems (hallucination, repetition) are often cited, but that is not documented as *the* reason. |
| D3 | Try Qwen3-VL-4B on the 12 GB server GPU | Nov 17 22:28 | To check whether a larger model than the 2B fits on the RTX 4070 with 4-bit NF4 and can be LoRA-trained | 4B was never compared with 2B on the same data |
| D4 | No larger model (such as 8B) | — | No record | 4B QLoRA already reached 11.6 GB reserved |
| D5 | QLoRA with NF4 | From the 2B project | The memory limits of 8 GB and later 12 GB GPUs | No QLoRA-vs-LoRA comparison |
| D6 | Do not use EXAONE | Nov 21 21:35 | Use the already-validated Qwen3-VL-4B language model instead | — |
| D7 | Final wording by rule templates (semi-automatic) | Nov 21 04:41 | Video-only recognition was limited; human-reviewed events → rule templates; "Qwen raw text is never adopted automatically" | Fact preservation |
| D8 | Reduce outputs to three fields (Nov 22), later to five reliable fields (Nov 27) | Nov 22 / Nov 27 | Winner and end type were too hard. TennisVL: "only fields that can be derived reliably; no invented labels". | No point-ending cause |
| D9 | Build own labelled data (18 → 46 → ZA 80 → AF 122) | Nov 20–26 | No real match rallies existed; AF was meant as an independent test | — |
| D10 | Treat the server-win bias as the main problem | Nov 24–27 | Service-winner over-prediction; AF best 88/122 below always-server; uninformative input still predicts "server wins" | — |
| D11 | Switch to TennisVL | Nov 27 07:55 | Expand the data with the public TennisVL dataset and test whether recognition improves | Own data (74 training points) was too small |
| D12 | Try different frame sampling | Nov 21 – Nov 28 | End-focus, Oracle16, post-end, TennisVL end-focus, dense / E0 / oracle | None beat r1 significantly |
| D13 | Train S2 on cleaned labels while **keeping r1** | Nov 27 23:19 | Test whether removing doubtful labels improves the winner | — |
| D14 | Train a Korean commentary QLoRA (v2) | Nov 27 03:42 | Goal: fine-tuned models handle both event recognition and wording | Not connected: TennisVL fields lack `finish_type` |
| D15 | Rule generator for the TennisVL fields | Nov 27 08:59 / Nov 28 03:16 | The commentary QLoRA needs `finish_type`, which the new VLM does not output | — |
| D16 | Build v3 and v3.1 | Nov 28 06:02 / 06:16 | Fix the remaining wording problems found in evaluation A; prepare an independent evaluation | — |
| D17 | **Keep r1 epoch 2** | Nov 27 16:51, 20:43, 23:19; Nov 28 03:07 | After balanced_pw, end-focus and S2: "keep r1 epoch 2 as the final model; S2 epoch 2 as comparison". **No explicit numeric rule was written.** | A conservative choice: equal accuracy, no clear improvement (see [model_selection.md](model_selection.md)) |
| D18 | **Keep generator v2** | Nov 29 03:15 | The pre-registered criterion was not met and v2 scored higher than v3.1 | — |
| D20 | **Run the official test once** on the frozen final configuration | Nov 29 07:34 | Fixed beforehand: model, checkpoint, prompt, decoding, data and code with checksums; test results not used for any re-selection | Winner 0.700 vs 0.624, p = 0.003 |
| D19 | Gemini review | — | **No record on the server** | Not claimed |

**December 2026**

| # | Decision | When | Recorded reason | Notes |
|---|---|---|---|---|
| D21 | Fix the evaluation protocol and seal test-B before new training | Dec 1 09:28 | Selection on val-B only; test-B evaluated once | test-B = different clips from the 19 test matches |
| D22 | Keep Qwen3-VL-4B, no 8B | Dec 3 | 8B QLoRA with the same settings ran out of memory on 12 GB; inference only | — |
| D23 | No seed 44 | Dec 3 | Time; both B seeds beat A, only seed 42 met the rule | Stability not claimed |
| D24 | **Final model B_s42_e2** | Dec 4 02:05 (approved) | Only candidate meeting PROTOCOL §4 | Adapter hashes 17/17 |
| D25 | Service keeps generator v2 **P0** | Dec 3–4 | P1 (no shot count) is more accurate only because it says less | — |
| D26 | Drop slice; 6 technique classes | Dec 5 07:29 | Pre-set 0.8 agreement rule (slice 0.75) | Lob kept after the user's confirmation; 5-class sensitivity reported |
| D27 | **Technique model (TC): research success, service NO-GO** | Dec 5 | S1–S4 passed; accuracy 0.58, lob recall 0.10, input rule not validated on the service segmenter | No further tuning |
