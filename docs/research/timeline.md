# Research Timeline

All times are 2026, KST.

**Where the dates come from**
- Session logs from the AI coding assistants.
- Experiment logs and reports.
- SHA-256 manifests.
- The Windows laptop audit.

**What the dates are not**
- They are not Git commit dates. The research had **no Git repository**; work was versioned in dated folders with `SHA256SUMS` files and backup folders.
- File modification times alone were not used to fix a date.

**Companion CSV**
- [`timeline.csv`](timeline.csv) holds 113 rows from the integrated reconstruction plus 1 row for the official test (114). They are **events by source**, not independent experiments: the same activity can appear once from the Windows audit and once from the server audit.
- The text is in Korean, as recorded. A `crosscheck_2026_11_29` column notes corrections found while preparing this release.

**Span of the work**
- **First confirmed research activity:** 2026-11-13 19:57, a baseline forehand inference on Windows. A Qwen3-VL-2B cache entry dated Nov 11 exists, but no download time or task could be confirmed.
- **Final decision:** 2026-11-29 03:15. **Last research activity:** the one-shot official test, 2026-11-29 07:34–07:59, with its analysis finished by 08:03.

## Phase 1 — Windows laptop (Nov 13–15)

| When | Where / tool | Event |
|---|---|---|
| Nov 13 19:57 | Windows, Codex | Baseline Qwen3-VL-2B forehand inference result file |
| Nov 13 23:04 | Windows | 20 forehand swing clips created (2–4 s each) |
| Nov 14 01:11 | Windows | 20 forehand labels; split 12/5/3 by source video |
| Nov 14 20:15 | Windows, Codex | Qwen3-VL-2B **smoke QLoRA** (2 samples, 2 updates) |
| Nov 14 20:27 | Windows, Codex | Qwen3-VL-2B **full QLoRA** (6 epochs, best val loss 1.46418, 673.97 s) |
| Nov 14 20:36 | Windows, Codex | Base vs LoRA on 3 test clips: 2.67 → 4.33 out of 12 (single-pass Codex scoring) |
| Nov 14 23:30 – Nov 15 01:09 | Windows, Codex | Five-stage prompt experiments (320/640 tokens) |

## Phase 2 — Server migration and 4B inference (Nov 17–19)

| When | Where / tool | Event |
|---|---|---|
| Nov 17 22:05 | Server, Codex | Server check: RTX 4070 12,282 MiB |
| Nov 17 22:19 | Server | Windows project `Tennis_VLM_Final` copied to the server |
| Nov 17 22:34 | Server, Codex | `tennis-vlm-env` created (torch 2.14.1+cu126, transformers 5.22.2, peft 0.21.3, bitsandbytes 0.50.2) |
| Nov 17 22:48–23:29 | Server, Codex | Qwen3-VL-4B NF4 smoke test, 3-video inference, 8/16 frames × 320/448 px sweep |
| Nov 18 00:23 | Server, Codex | Review packet with 88 claims (left unscored) |
| Nov 19 02:21–02:35 | Windows → server | 134 videos transferred; decoding audit 134/134 |
| Nov 19 02:49–20:44 | Server, Codex | Forehand candidates extracted and reviewed in Windows Excel |

## Phase 3 — Pivot to match commentary (Nov 19–21)

| When | Where / tool | Event |
|---|---|---|
| **Nov 19 23:39** | Server, Codex | **Topic changed from forehand analysis to Korean match commentary.** No reason was written down. |
| Nov 19 23:41 – Nov 20 00:56 | Server, Codex | Base model on practice rallies, prompt revision |
| Nov 20 01:11–01:55 | Server, Codex | Data-collection workflow; 4 match videos → 18 points (M01–M04) |
| Nov 20 02:47 | Server, Codex | AI analysis drafts for the 18 points (not labels) |
| **Nov 21 02:53** | Windows → server | **`gold-final`**: 18 points uploaded from a Windows Excel file (11 reviewed, 7 pending); validation 18/18 |
| Nov 21 02:57–04:40 | Server, Codex | Six prompting and pipeline evaluations (E01–E06) |
| Nov 21 04:41–05:15 | Server, Codex | Semi-automatic commentary web system (port 8765) |
| **Nov 21 05:23** | Server | **Work moved from Codex to Claude Code.** The Codex web system was backed up at 05:45. |
| Nov 21 20:49–21:06 | Server web tool, opened from Windows | The 7 pending points reviewed and **M01_P05 event corrected** → **`gold-reviewed-20261121-210646`** |
| Nov 21 21:13 | Server, Claude Code | Saved outputs re-scored on `gold-reviewed`, without new inference |
| Nov 21 21:36 | Server, Claude Code | **First server-side tennis QLoRA** (text events → commentary) |

## Phase 4 — Own datasets (Nov 21–27)

| When | Event |
|---|---|
| Nov 21 23:58 – Nov 22 01:20 | ADD 28 reviewed → 46 points (`gold-combined`) |
| Nov 22 01:23–02:37 | Multimodal QLoRA smoke, events v2, core3; scoreboard feasibility |
| Nov 23 18:41 – Nov 24 15:31 | ZA (Zverev–Alcaraz): automatic segmentation (84 → 80), web labelling |
| Nov 24 15:38 | QLoRA v3 on 124 points. A GPU job of another user delayed the memory test; training resumed at 19:43. |
| Nov 24 22:13 – Nov 25 13:37 | End-type analysis, last-shot detection, Oracle16, ZA adaptation (F42), F/H-type models |
| Nov 25 19:43 – Nov 26 05:12 | AF (Alcaraz–Fritz): segmentation v2, web labelling 128 points |
| Nov 26 05:20 | AF frozen at 122 points for evaluation |
| Nov 26 05:03–07:40 | AF one-shot evaluation (best 88/122 < always-server 89/122); GPT API attempt failed (5/5 credit errors); scoreboard winner |
| Nov 27 03:22–06:39 | Name mapping, commentary QLoRA v2, AF commentary evaluation, post-end frames, video-dependency diagnosis |

## Phase 5 — TennisVL fine-tuning (Nov 27–28)

| When | Event |
|---|---|
| Nov 27 07:55 | TennisVL integration (label mapping, clip download by HTTP range) |
| Nov 27 08:45 | smoke40 aborted (11.01 GiB reserved) → `empty_cache` added → smoke40b OK |
| Nov 27 08:48 – ≈11:56 | **r1** training: 2 epochs, 1,558 steps, 11,237 s |
| Nov 27 12:31 | Validation 340: base, F42, r1 epoch 1 and 2 |
| Nov 27 14:11 | balanced_pw training and evaluation |
| Nov 27 16:51 | End-focused frames (ef) |
| Nov 27 20:45 | Label decomposition and 24 human checks |
| Nov 27 23:21 | **S2** (cleaned labels) training |
| Nov 28 00:36–00:54 | Dense / E0 / oracle sampling; error analysis; label sensitivity |

## Phase 6–7 — Commentary generator, human evaluation, decision (Nov 27–29)

| When | Event |
|---|---|
| Nov 27 08:59 | Rule generator v1 for the five TennisVL fields (later used by the 8771 demo) |
| Nov 28 03:07–03:18 | r1 vs S2 commentary scoring → generator **v2** |
| Nov 28 03:37 | Human evaluation A: v1 vs v2, 40 pairs |
| Nov 28 06:08–06:20 | v3, v3.1; evaluation B set frozen (108 items) |
| Nov 28 06:52 – Nov 29 02:55 | Human evaluation B sessions (rater IDs R1, R2, R3) |
| Nov 29 02:56 | Pre-registered analysis: criterion not met (−0.364) |
| **Nov 29 03:15** | **Final decision: r1 epoch 2 + generator v2** |
| Nov 29 03:21– | Thesis tables, presentation evidence, history reconstruction, this repository |
| **Nov 29 07:34–07:59** | **Official test subset (380 points, 19 matches) evaluated once** with the frozen r1 epoch 2 + v2: winner 0.700 vs always-server 0.624, McNemar p = 0.003 |

## Phase 8 — Data scaling, final model B, service, technique study (Dec 1–5)

Source: the December progress log (`PROGRESS_20261201.md`, not in this repository) and the result files in `results/metrics/`.

| When | Where / tool | Event |
|---|---|---|
| Dec 1 09:28 | Server, Claude Code | Evaluation protocol fixed; val-B (680) and test-B (380) drawn; test-B labels sealed |
| Dec 1 | Server, Claude Code | Inference web service with chunked upload (port 8781, mock); "> 200 MB fails" traced to the browser and fixed |
| Dec 1 19:41 – Dec 2 04:28 | Server, Claude Code | B s42 trained and evaluated (6,442 clips, 6.6 h); val-B winner MF1 0.704 vs A 0.625 |
| Dec 2 17:34 | Server, Claude Code | Qwen3-VL-8B feasibility: inference OK (7.36 GiB), QLoRA OOM |
| Dec 2–3 | Server, Claude Code | B s43, D (21k) s42/s43, schedule and G0 studies; none met the rule except B_s42_e2 |
| Dec 3 17:17 / **Dec 4 02:05** | Server, Claude Code | Selection script picks **B_s42_e2**; user approval |
| **Dec 4 02:07–02:56** | Server, Claude Code | **test-B evaluated once**: winner MF1 0.713 vs r1 0.627, McNemar p = 0.029 |
| Dec 4 02:59–07:58 | Server, Claude Code | M1 multitask (pre-registered): negative result |
| Dec 4 08:32–09:30 | Server, Claude Code | Real-model web integration; ZA set 1 (33/33) and AF 3 sets (119/119) |
| Dec 5 03:10–07:29 | Server, Claude Code + author | Technique label audit: 117 blind items + 21 re-reviewed; 6 classes (slice dropped) |
| Dec 5 07:08 | Server | G2 blind ratings unblinded (fact accuracy base 0.58, B 0.81) |
| **Dec 5 07:31–09:35** | Server, Claude Code | **TC/TS experiment** (pre-registered, once): TC macro-F1 0.533, S1–S4 passed; service **NO-GO** |
| Dec 5 09:39–09:58 | Server, Claude Code | Service restart; `ImportError` on full-match jobs fixed; 343 MB video → 51/51 points |

