# Labelling History

**Who labelled**
- Every label saved through the project's web tool records the **same single reviewer ID**. The person behind it is not named here.
- There are no separate "AF" or "ZA" worker versions and no merged multi-annotator versions.

**AI involvement**
- AI drafts (Qwen3-VL observations) and AI coding assistants supported the process.
- Final labels were human decisions saved through the tool.

## 1. The 18 gold points: two distinct versions

| Version | Time (2026-11-21, KST) | How it was made | State |
|---|---|---|---|
| AI draft | Nov 20 03:10 | Qwen3-VL-4B observations in Excel | Not labels; no point winner decided |
| **`gold-final`** | **02:53** | Edited in a Windows Excel file, then uploaded and validated on the server (18 video hashes matched, JSONL 18/18). The Excel editing happened off the server, and **who edited it is not recorded there**. | 11 reviewed, 7 pending |
| **`gold-reviewed`** | **21:06** | The 7 pending points were reviewed in the server web tool, which was opened from a Windows browser (history 20:49–21:06). One event was corrected: **M01_P05**, shot 4 changed from "backhand cross-court angle winner" to "backhand cross-court passing-shot winner" (`event_override` at 21:06:05). | 18 reviewed |

**Cross-check made for this release**
- The Windows-side audit lists a "review export" at 20:45–21:06 and says it was not clear whether this corrected version reached the server.
- The server records resolve this:
  - the correction is in the server web history and in `gold-reviewed-20261121-210646`;
  - the re-scoring report of 21:13 checks `M01_P05_override_applied` and passes.
- Whether the Windows export file is byte-identical to the server export cannot be checked, because the Windows file is not on the server.

## 2. Additional points and normalisation (Nov 21–22)

- ADD_01–ADD_28 were reviewed once each in the web tool → 46 points.
- `gold-mm-events-v2` applied rule normalisation recorded in a 55-row log:
  - session assignment;
  - shot counts: a double fault is 0 rally shots; a return that was actually struck counts as shot 2.
- Two points without a confirmed session (ADD_12, ADD_25) were later dropped from the v3 training view → 44.

## 3. ZA — Zverev–Alcaraz (Nov 23–24)

- Automatic point segmentation of two sets gave 84 candidates; 4 were excluded, leaving 80 points.
- Points were labelled in the web match tool. The history has 87 entries, with 3 points reopened.
- For training only, derived views were normalised by the researcher's decision:
  - service winner = 2 shots;
  - double fault = 0 shots with 2 serve attempts.
- The original annotations were kept unchanged.

## 4. AF — Alcaraz–Fritz (Nov 25–26)

**Segmentation**
- Segmentation v1 gave 124 candidates.
- v2 used new boundaries, with 6 manual splits and 16 boundary revisions.
- Typical segmentation problems: two points merged into one, and segments with no play, caused by highlight editing and court colours.

**Labelling and freeze**
- 128 points were labelled in `/label-af`, with 139 backups and 140 history entries.
- 12 revisions were made, including 1 winner change, 1 end-type change and 1 last-hitter addition. **None were used for training.**
- The set was frozen at 122 points at 05:20 on Nov 26. Two consistency warnings remained at freeze time.

## 5. TennisVL label checks (Nov 27–28)

**Training labels**
- Labels were decomposed by comparing the annotated winner (A) with the winner implied by score transitions (C). They agreed 95.2 % of the time.
- 24 disagreements were checked by a human (H24); of 12 A ≠ C cases, 9 were annotation errors.
- Result: the S2 training set, with 116 clips removed and 9 relabelled.

**Validation labels**
- 7 possibly wrong validation labels were found by a blind review.
- They were **not** changed. Instead, a sensitivity analysis computes results under the assumed corrections; the official metrics use the original labels.

## 6. Labelling tools (code in this repository)

| Tool | Code |
|---|---|
| Point review, event correction, export | `project/semiauto-commentary/review_store.py`, `export_review.py`, `static/app.js` |
| Additional points | `additional_store.py`, `static/additional.*` |
| Full-match (ZA) labelling | `match_store.py`, `static/match.*` |
| Last-shot review | `lastshot_store.py`, `static/lastshot.*` |
| AF labelling | `af_label_store.py`, `static/label_af.*` |
| AF consistency checks | `project/experiments/af-independent-eval-20261125/scripts/check_labels_af.py` |
| Codex original version | `project/backups/semiauto-commentary-20261121-054524/`, keeping only the files that later changed |
