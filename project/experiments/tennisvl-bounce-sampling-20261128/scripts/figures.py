"""세 방식 프레임 배열 비교 그림 12개(1–2구·3–4구·5구+ 각 4, seed 42, 경기당 1개). 행: 균등 / End-focused / 바운스 중심 Dense(Oracle).
각 칸에 시각(초)과 바운스와의 차이(Δ). 바운스에 가장 가까운 칸은 빨간 테두리, ±0.08초 이내면 초록 표시. 출력: figures/cmp_XX.jpg, figures/index.html"""
import html, json, random, sys
from pathlib import Path
import cv2
cv2.setNumThreads(1)
sys.path.insert(0, str(Path(__file__).resolve().parent)); import common as C  # noqa: E402
cases, _ = C.load(); rng = random.Random(42); used = set(); pick = []
for b in ('1-2', '3-4', '5+'):
    pool = [c for c in cases if C.bucket(c['shot_count']) == b]; rng.shuffle(pool); k = 0
    for c in pool:
        if k == 4: break
        if c['match_id'] in used: continue
        pick.append(c); used.add(c['match_id']); k += 1
W = 118
def tile(cap, fps, n, t, b, near):
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, int(round(t * fps)))); ok, f = cap.read()
    f = cv2.resize(f, (W, int(W * f.shape[0] / f.shape[1]))) if ok else None
    d = t - b; col = (0, 200, 0) if abs(d) <= 0.08 else (255, 255, 255)
    cv2.rectangle(f, (0, 0), (W, 26), (0, 0, 0), -1); cv2.putText(f, f'{t:.2f}s', (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
    cv2.putText(f, f'd{d:+.2f}', (2, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1)
    if near: cv2.rectangle(f, (0, 0), (W - 1, f.shape[0] - 1), (0, 0, 255), 3)
    return f
items = []
for i, c in enumerate(pick, 1):
    cap = cv2.VideoCapture(str(C.R1 / 'data/clips' / f"{c['clip_id']}.mp4")); rows = []
    for name, ts in (('uniform', c['uniform']), ('end-focused', c['endfocus']), ('dense (oracle)', C.dense(c['n_src'], c['fps'], c['bounce']))):
        j = min(range(len(ts)), key=lambda k: abs(ts[k] - c['bounce']))
        tl = [tile(cap, c['fps'], c['n_src'], t, c['bounce'], k == j) for k, t in enumerate(ts)]
        tl += [tl[0] * 0] * (16 - len(tl)); row = cv2.hconcat(tl)
        lab = cv2.copyMakeBorder(row, 18, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cv2.putText(lab, f"{name}: nearest |d| = {abs(ts[j] - c['bounce']):.3f}s  ({len(ts)} frames)", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1); rows.append(lab)
    img = cv2.vconcat(rows); p = C.ROOT / 'figures' / f'cmp_{i:02d}.jpg'; cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    items.append({'no': i, 'clip_id': c['clip_id'], 'bucket': C.bucket(c['shot_count']), 'shots': c['shot_count'], 'subtype': c['subtype'], 'T': round(c['T'], 2),
                  'bounce': round(c['bounce'], 2), 'last_hit': round(c['last_hit'], 2), 'img': p.name})
(C.ROOT / 'figures/figures.json').write_text(json.dumps(items, ensure_ascii=False, indent=1))
body = ''.join(f"<section><h2>#{x['no']} · {x['bucket']}구({x['shots']}구) · {html.escape(x['subtype'])}</h2><p class='mu'>{html.escape(x['clip_id'])} · 클립 {x['T']}s · 마지막 타구 {x['last_hit']}s · <b>주석 바운스 {x['bounce']}s</b></p><img src='{x['img']}' alt='#{x['no']}'></section>" for x in items)
(C.ROOT / 'figures/index.html').write_text(f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>바운스 샘플링 비교</title>
<style>:root{{--bg:#fafaf8;--fg:#1d1d1b;--mu:#6b6b66}}@media (prefers-color-scheme:dark){{:root{{--bg:#151513;--fg:#ececea;--mu:#9a9a94}}}}body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1900px;margin:0 auto;padding:16px}}
img{{width:100%;border-radius:4px}} .mu{{color:var(--mu);font-size:13px}} h2{{font-size:17px;margin:22px 0 2px}}</style></head><body><h1>마지막 바운스 주변 프레임 — 균등 / End-focused / Dense(Oracle)</h1>
<p class="mu">Oracle 진단: 바운스 시각은 정답 주석에서 얻음(실제 추론 불가). 빨간 테두리 = 바운스에 가장 가까운 프레임, d = 프레임 시각 − 바운스 시각(초), 초록 d = ±0.08초 이내.</p>{body}</body></html>""")
print(len(items), [(x['no'], x['bucket']) for x in items])
