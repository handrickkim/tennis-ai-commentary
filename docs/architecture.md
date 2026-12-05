# Architecture

## Final research configuration

> **Update (Dec 5, 2026).** The VLM in the final system is now **B_s42_e2** (same recipe as r1, 6,442 training clips). The diagram below shows the November r1 configuration; the pipeline is otherwise the same. The web service that wraps it is described in [web_service.md](web_service.md); model selection and test-B are in [final_model.md](final_model.md).

```mermaid
flowchart TB
    subgraph Recognition["Recognition (GPU)"]
        V[Point clip] --> S["Frame sampling (variable16)<br/>≤ 5 s → 8 · ≤ 10 s → 12 · longer → 16 frames<br/>longest side 640 px"]
        S --> M["Qwen3-VL-4B-Instruct (NF4)<br/>+ LoRA r1 epoch 2 (language model only)"]
        M --> J["JSON: server, shot_count, last_shot, end_phase, point_winner"]
    end
    subgraph Wording["Wording (CPU, deterministic)"]
        J --> VAL["BR.validate: value ranges,<br/>conflicting fields dropped"]
        VAL --> SIT["situation(): shot bucket × winner side × phase"]
        SIT --> PICK["pick(): template chosen by hash(seed_key)"]
        PICK --> CHK["check_v2(): re-read sentence →<br/>server / winner / shot count = input?"]
        CHK -->|pass| OUT[Korean sentence]
        CHK -->|fail| SAFE[Shortest safe sentence]
    end
```

Frame rule: `var_count16(T) = min(8 if T ≤ 5 s, 12 if T ≤ 10 s, else 16)`, defined in `tennisvl-qlora-20261128/scripts/extract_frames.py`. Frame positions come from `var_indices` in `project/experiments/fullmatch-zverev-alcaraz-20261123/extract_frames_var.py`.

## Components and code

| Component | Code | Notes |
|---|---|---|
| Five-field label rules | `project/experiments/tennisvl-qlora-20261128/scripts/labels.py` | Derived from TennisVL annotations |
| Prompt and training loop | `tennisvl-qlora-20261128/scripts/train.py` | Reuses `multimodal-core3-20261122/core3_fold.py`, which loads the base model through `finetune-20261121-d9de859ba5/common.py` |
| Evaluation | `tennisvl-qlora-20261128/scripts/evaluate.py` | Gold labels are used only for scoring, never as input |
| Generator v1 | `project/experiments/commentary-bridge-tvl-20261128/bridge.py` | 5 templates; used by the 8771 demo |
| **Generator v2 (final)** | `project/experiments/tennisvl-commentary-bridge-v2-20261128/bridge_v2.py` | 36 templates; imports v1 for validation and hold logic |
| Generator v3 / v3.1 | `tennisvl-commentary-bridge-v3-20261128/`, `tennisvl-commentary-bridge-v3_1-20261128/` | Not adopted |
| Commentary QLoRA (separate) | `project/experiments/commentary-qlora-v2-prep-20261127/` | Needs `finish_type`; not connected |
| Demo (8771) | `project/service-demo-tvl-20261128/` | Stored predictions + v1; only `POST /api/bridge` runs live, on the CPU |
| Labelling and review system (8765) | `project/semiauto-commentary/` | Standard-library HTTP server, vanilla JS |

## What each stage can and cannot say

- **Players** are named from metadata. The VLM only reports *top / bottom* screen position.
- **Point-ending cause** (ace, out, net) is not an output field, so the generator never states it.
- **Forehand/backhand** is treated as uncertain by default because r1 never predicted a backhand on validation, so the generator omits it.
- **Fact preservation is not truth.** The check guarantees that the sentence restates the VLM output; it does not make that output correct.

## Two hand-offs between tools

- **Codex** built the first semi-automatic web system (`server.py`, `domain.py`, `static/`) on Nov 21 at 04:41. Its original is kept, with only the files that later changed, in `project/backups/semiauto-commentary-20261121-054524/`.
- **Claude Code** took over at 05:23 and added these storage modules:
  - `review_store.py`
  - `additional_store.py`
  - `match_store.py`
  - `lastshot_store.py`
  - `af_label_store.py`
