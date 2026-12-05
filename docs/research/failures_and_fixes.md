# Failures and Fixes

All dates are 2026, KST. "Status" says whether each problem was fixed.

| # | When | Problem | Cause (as recorded) | Action | Status |
|---|---|---|---|---|---|
| 1 | Nov 14 | 2B LoRA still claimed racket–ball contact that was not visible | Model limitation | Documented; the topic later changed | Not solved |
| 2 | Nov 17 | Codex sandbox commands failed (`bwrap: loopback ... Operation not permitted`) | Sandbox networking | Rerun after the approval review | Fixed |
| 3 | Nov 17 | Migrated 2B project could not run (CPU-only torch, missing packages) | Environment | New `tennis-vlm-env` | Fixed |
| 4 | Nov 17 | 4B output truncated at 640 tokens | Token limit | Input sweep → 8 frames · 448 px | Partly |
| 5 | Nov 19 | Base 4B: repetition, Chinese characters, wrong positions | Untuned model | Reported as is, without cherry-picking | Not solved (part of the reason to pivot) |
| 6 | Nov 20 | 134 videos contained no real match rallies | Practice footage | 4 match videos uploaded | Fixed |
| 7 | Nov 21 | Improved prompt reduced every ending to "double fault" (1/11) | Prompt | Not adopted | — |
| 8 | Nov 21 | **Two-stage commentary was empty in 0/18 cases** | JSON schema instruction (not the parser) | Diagnosed; natural-language and oracle tests | Cause found; quality not solved |
| 9 | Nov 21 | Original MP4s stalled over HTTP and in OpenCV | Container format | WebM previews generated (originals kept) | Worked around |
| 10 | Nov 21 | Video-only recognition of winner and end type was low (3/11, 5/11) | Model and input | **Redesigned: human-reviewed events → rule templates** | Worked around by design |
| 11 | Nov 21 | M01_P05 event mismatch could only be noted | Missing web feature | Event-override feature added | Fixed |
| 12 | Nov 22 | Multimodal smoke: very low winner and end-type accuracy | Task too complex, imbalance | Reduced to three fields | Partly |
| 13 | Nov 22 | 12 of 18 clips had no scoreboard update | Clip boundaries | Used a full match (ZA) | Worked around |
| 14 | Nov 24 | Another user's process held the GPU | Shared server | Waited and retried | Fixed |
| 15 | Nov 24 | Service winners over-predicted | Data and model | Constrained generation (87/98, below 95 % → stopped), Oracle16, ZA adaptation, F/H models | Partly |
| 16 | Nov 24 | Shot-count conventions differed between sources | Annotation conventions | Normalised in derived training views only | Fixed |
| 17 | Nov 25 | Frame-difference last-shot detector gave false positives | Method limit | Human review of 24 points; audio comparison | On hold |
| 18 | Nov 25 | `reset_peak_memory_stats` called before CUDA was initialised | Code order | Fixed and rerun | Fixed |
| 19 | Nov 25 | ZA adaptation stopped automatically at 11.30 GiB reserved (gate 11 GiB) | Memory fragmentation | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` → 10.87 GiB | Fixed |
| 20 | Nov 25 | AF automatic segmentation merged points and produced empty segments | Highlight edits, court colour | Segmentation v2, 6 manual splits, an exclude button | Fixed |
| 21 | Nov 26 | AF label consistency warnings | Changes of judgement during review | Re-reviewed; 2 warnings remained when frozen | Mostly fixed |
| 22 | Nov 26 | **GPT API comparison: 5/5 calls `credit_balance_exhausted`** | API credit | Not retried | **Not solved; no comparison exists** |
| 23 | Nov 27 | Post-end +2 s frames made results worse (0.420 → 0.287) | — | Stopped | Failure recorded |
| 24 | Nov 27 | Usage quota of the coding assistant ran out | Tool limit | Handoff note written, then resumed | — |
| 25 | Nov 27 | smoke40 stopped at 11.01 GiB reserved | Mixed 8/12/16-frame inputs fragmented the cache | `torch.cuda.empty_cache()` after each clip | Fixed |
| 26 | Nov 27 | One TennisVL test match was misaligned in time | Source clips | Excluded **before** evaluation (400 → 380) | Fixed |
| 27 | Nov 27–28 | **Server-win bias** (predicted 0.794 vs true 0.671) | Model; uninformative input still predicts "server wins" | balanced_pw (worse), end-focus (worse), S2 (moved the errors), dense/oracle frames (not significant) | **Not solved** |
| 28 | Nov 27–28 | Backhand never predicted | Model | Forehand/backhand suppressed in the generator | Worked around |
| 29 | Nov 27–28 | Some videos failed to decode in headless Firefox | Unknown (OpenCV decodes them) | Recorded | Not solved |
| 30 | Nov 28 | Generator v1: 64 unsupported "2-shot rally" phrases, names repeated 79.7 % | Templates | Generator v2 | Fixed |
| 31 | Nov 28 | v2 judged "not broadcastable" for 33 % of outputs in a one-rater review | Templates | v3 → v3.1 | **v3.1 scored lower than v2 in evaluation B** |
| 32 | Nov 28 | Evaluation B UI posted duplicate saves (1, 2, 4, 8, …) and the video lagged | Event handler re-registered on every save | Event delegation and button lock (Amendment 001); 3,406 ms → 113 ms | Fixed |
| 33 | Nov 28–29 | Evaluation B: two scales almost identical (647/648); α 0.150 | Design and raters | Reported as is | Limitation |

**December 2026**

| # | When | Problem | Cause | Fix | Status |
|---|---|---|---|---|---|
| 34 | Dec 1 | "Uploads over 200 MB fail" | Browser: the default point tab rejected large files instead of switching to chunked full-match upload | Upload mode switched automatically (front end only) | Fixed |
| 35 | Dec 1–2 | Backhand collapse depending on checkpoint (A_e2 0 predictions, B_e1 0, B_e2 429 vs 279 true) | Model / training length | Reported; selection rule does not use it | Open |
| 36 | Dec 2 | 8B QLoRA OOM on 12 GB | Model size | Stayed on 4B | Accepted |
| 37 | Dec 3 | One TennisVL test annotation excerpt printed on screen | While counting commentary-transcript strings in the TennisVL source files, about 600 characters of the test-split file were printed | Recorded before test-B; nothing changed; impact ≤ 1 clip | Recorded |
| 38 | Dec 4 | M1 (JSON + commentary) lowered winner accuracy (−4.1 pp) | Multitask interference | Recognition and wording kept separate | Negative result |
| 39 | Dec 5 | Technique labels: lob blind agreement 0.50, slice 0.70 | Metadata labels | 21-item re-review; slice dropped | Fixed by design |
| 40 | Dec 5 | All full-match jobs failed with `ImportError ... court_score` after any point inference | Two modules named `extract_frames.py`; model loading put the wrong folder first on `sys.path` | Load the intended file by path in `match_analysis.py`; verified with a 343 MB video | Fixed |
