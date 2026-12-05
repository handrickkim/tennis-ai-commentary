# Web Service (TennisCast inference web, Dec 2026)

Code: [`project/inference-web-20261201/`](../project/inference-web-20261201). It uses the Python standard-library HTTP server, OpenCV, and the same model and generator code as the evaluations. No web framework is involved.

## 1. Structure

```mermaid
flowchart TB
    subgraph Browser
      U1[Point clip upload<br/>1–90 s, ≤ 200 MB] 
      U2[Full match: chunked upload 10 MB<br/>≤ 10 GB · 4 h, or pick a server video]
      V[Timeline + video sync<br/>segment edit · re-analyse]
      S[speechSynthesis<br/>browser TTS]
    end
    subgraph Server["infer_server.py (127.0.0.1)"]
      UP[chunked_upload.py<br/>per-chunk + full SHA-256,<br/>size/format/disk checks, TTL cleanup]
      PR[match_analysis.probe<br/>HSV histogram + court score per frame]
      SG[auto segmentation<br/>ZA rule / AF v2 rule, auto choice]
      FX[frame extraction<br/>variable, ≤ 16 frames, ≤ 640 px]
      M[Qwen3-VL-4B NF4 + B_s42_e2 LoRA<br/>lazy load, one at a time]
      J{{5-field JSON}}
      G[generator v2 P0]
      TL[timeline.json · result.json · commentary.txt]
    end
    U1 --> FX
    U2 --> UP --> PR --> SG --> FX --> M --> J --> G --> TL --> V
    TL --> S
```

| File | Role |
|---|---|
| `infer_server.py` | HTTP API, job state (`job.json`), model backend (Qwen or mock), point and match jobs |
| `chunked_upload.py` | Resumable chunked upload with validation and cleanup |
| `library.py` | Server-side videos from approved folders only, selected by opaque ID; no path input, symlinks excluded |
| `match_analysis.py` | probe → segmentation → per-point analysis → `timeline.json` |
| `segment_edit.py` | User edits to segments (add, delete, adjust) with a revision history |
| `static/` | `index.html`, `app.js` (point), `match.js` (full match), `app.css` |
| `tests/` | mock-backend flow tests, UI sync tests (Node), real-model integration and evaluation-parity scripts |

**Resource controls**
- Full-match jobs are serialised by a semaphore, one at a time.
- The model is loaded once and inference runs under a lock.
- The start script (`service_1205/scripts/start_8783.sh`) refuses to start if the adapter hashes do not match or another process is using the GPU.

## 2. Verification

| Date | Test | Result |
|---|---|---|
| Dec 4 | Integration with the real model, 3 clips | 3/3 done. The web path matches the evaluation code's raw output, prediction and commentary 3/3. Inference ≈ 4 s/clip, peak 4.09 GiB |
| Dec 4 | ZA set 1, from the web UI | 489 s video in 300 s, 33/33 points analysed |
| Dec 4 | AF 3 sets, offline with the same functions | 1,446 s video in 1,303 s, 119/119 |
| Dec 4 | Mock regression and UI sync | 18/18 and 34/34 mock flow checks; 16/16 UI sync checks on the real ZA timeline |
| Dec 5 | Restart smoke test | 6 steps passed, 13.1 s end to end (inference 4.35 s), same output as Dec 4 |
| **Dec 5** | **Large video after the ImportError fix** | see §3 |

### Large-video verification (Dec 5, 09:48–09:57, real model)

Raw output: [`results/metrics/web_large_video_verification_1205.json`](../results/metrics/web_large_video_verification_1205.json). Script: `project/experiments/addl-research-20261201/service_1205/scripts/verify_large_1205.py`.

| Step | Result |
|---|---|
| Small point clip first (the condition that triggered the bug) | done, 15.1 s |
| 2 GB upload session | **created (201) and cancelled (200). The 2 GB file itself was not transferred or processed.** |
| 11 GB / `.txt` / 0 bytes | rejected: 413 "over the 10.0 GB limit" / 415 unsupported format / 400 invalid size |
| **343 MB full-match video (359,189,273 B)** | chunked upload in 3.6 s, SHA-256 matched |
| Segmentation → inference → timeline | **679 s of video processed in 426 s; 51 points segmented, 51/51 analysed, 0 failed;** 51 commentaries; `timeline.json` downloaded (200) |
| The 79 MB video that failed before | 11/11 points, 96 s |
| Small point clip again | done, 6.0 s |
| Resources | server RSS peak 2.3 GiB; GPU memory peak 4.5 GiB (4,624 MiB, whole GPU) |
| Temp files | no leftover chunk files; the cancelled session folder was removed |

**Processing vs accuracy**
- "51/51, 0 failed" means every segmented point went through the pipeline without a system error.
- It says nothing about whether the predictions are correct. This match has no labels.
- Prediction accuracy is reported in [final_model.md](final_model.md).

## 3. Bug fix: ImportError on full-match analysis (Dec 5)

**Symptom**
- Every full-match job failed at the segmentation step with `ImportError: cannot import name 'court_score' from 'extract_frames'`.
- The first report was "uploads over 200 MB fail". The 242 MB upload, the 79 MB server video and the 1-set server video all failed the same way.

**Cause: two modules named `extract_frames.py`**
- `experiments/multimodal-smoke-20261122-1160ee81/extract_frames.py` has `court_score`.
- `experiments/tennisvl-qlora-20261128/scripts/extract_frames.py` (TennisVL frame extraction) does not.
- Loading the model imports `evaluate.py`, which runs `sys.path.insert(0, .../tennisvl-qlora-20261128/scripts)`.
- After the first point inference, `from extract_frames import court_score` therefore resolved to the wrong file.
- On Dec 4 the full-match run happened before any point inference, so the bug did not show. The bug had nothing to do with file size.

**Fix:** one function in `match_analysis.py` loads the intended file by path instead of by module name.

```python
def _court_score():
    import importlib.util
    name = 'mm_smoke_extract_frames'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, X / 'multimodal-smoke-20261122-1160ee81/extract_frames.py')
        m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return sys.modules[name].court_score
```

**Verification:** the sequence in §2 reproduces the failing order (point inference first, then a full match) and passes.

**Earlier, related problem (Dec 1): "uploads over 200 MB fail"**
- That one was in the browser. The default point tab rejected files over 200 MB with a size error instead of switching to the chunked full-match upload.
- The fix was a front-end change only: the upload mode is switched automatically.

## 4. Limits

- **Post-match only.** The service processes after the match and is not a live commentary stream. A 679 s video took 426 s.
- **Speech.** Audio is the browser's built-in speech synthesis, not a server TTS.
- **Formats.** There is no transcoding, because ffmpeg is not installed. Only formats OpenCV can read are accepted: mp4, webm, mov, m4v, mkv.
- **Segmentation.** It is validated only on the two broadcasts it was developed on (ZA, AF).
- **Content.** The service reports the 5 fields and v2 commentary only. The technique classifier (TC) is not included ([shot_technique.md](shot_technique.md)).
- **Access.** The service binds to 127.0.0.1. There is no public demo.
