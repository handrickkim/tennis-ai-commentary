"""review/points.json → review/index.html (+ review/clips/ 심볼릭 링크; 영상 복사·재배포 없음)."""
import html, json, os
from pathlib import Path
OUT = Path(__file__).resolve().parent.parent / 'review'; D = json.loads((OUT / 'points.json').read_text()); (OUT / 'clips').mkdir(exist_ok=True)
def tl(p, W=900):
    T = p['clip_len_s']; x = lambda t: 10 + (W - 20) * t / T; s = [f'<svg viewBox="0 0 {W} 92" width="100%" role="img" aria-label="timeline">',
         f'<line x1="10" y1="30" x2="{W-10}" y2="30" class="ax"/>']
    for t in p['r1_frame_times_s']: s.append(f'<line x1="{x(t):.1f}" y1="52" x2="{x(t):.1f}" y2="62" class="r1"/>')
    for t in p['ef_frame_times_s']: s.append(f'<line x1="{x(t):.1f}" y1="68" x2="{x(t):.1f}" y2="78" class="ef"/>')
    for k, t in enumerate(p['hit_times_s']): s.append(f'<circle cx="{x(t):.1f}" cy="30" r="5" class="hit"><title>타구 {k+1}: {t}s</title></circle>')
    for t in p['bounce_times_s']:
        if t is not None and 0 <= t <= T: s.append(f'<rect x="{x(t)-3:.1f}" y="17" width="6" height="6" class="bn"/>')
    lh = p['last_hit_s']; s.append(f'<rect x="{x(lh):.1f}" y="8" width="{x(T)-x(lh):.1f}" height="44" class="tail"/>')
    s.append(f'<text x="10" y="90" class="lb">0s</text><text x="{W-10}" y="90" text-anchor="end" class="lb">{T}s (클립 끝)</text>')
    s.append('<text x="12" y="60" class="lb">r1</text><text x="12" y="76" class="lb">ef</text></svg>'); return ''.join(s)
cards = []
for p in D['points']:
    v = OUT / 'clips' / Path(p['video']).name
    if not v.exists(): os.symlink(p['video'], v)
    g = p['gold']; ls = p['last_shot_raw']; sc = p['score_before']
    cards.append(f'''<section class="card" id="p{p['no']}"><h2>#{p['no']} · {html.escape(p['cell'])}</h2>
<p class="sub">{html.escape(p['clip_id'])}</p>
<div class="row"><video controls preload="metadata" src="clips/{html.escape(v.name)}"></video>
<table><tr><th>서버</th><td>{g['server']} ({html.escape(p['server_name'])})</td></tr><tr><th>리시버</th><td>{html.escape(p['returner_name'])}</td></tr>
<tr><th>득점(정답)</th><td><b>{g['point_winner']}</b> ({html.escape(p['winner_name'])})</td></tr><tr><th>랠리 길이</th><td>{g['shot_count']}구</td></tr>
<tr><th>마지막 타구(정답)</th><td>{g['last_shot']} · {g['end_phase']}</td></tr>
<tr><th>원본 마지막 타구</th><td>{html.escape(f"{ls['hitter']} / {ls['type']} / {ls['wing']} / {ls['shot_outcome']} / {ls['direction_rough']}")}</td></tr>
<tr><th>원본 결과</th><td>{html.escape(p['point_outcome_raw'])}</td></tr>
<tr><th>직전 점수</th><td>{html.escape(json.dumps(sc.get('points_in_current_game'), ensure_ascii=False))} · 게임 {html.escape(json.dumps(sc.get('games_in_current_set'), ensure_ascii=False))}</td></tr>
<tr><th>클립 / 마지막 타구</th><td>{p['clip_len_s']}s / {p['last_hit_s']}s → 종료 후 <b>{p['end_minus_last_hit_s']}s</b></td></tr>
<tr><th>모델 예측</th><td class="muted">{html.escape(p['pred'])}</td></tr></table></div>
{tl(p)}
<p class="cap">● 타구 ▪ 바운스 · 음영 = 마지막 타구 이후 · r1/ef 눈금 = 각 규칙이 모델에 준 프레임 시각</p>
<img src="{p['strip']}" alt="종료 구간 프레임 #{p['no']}" loading="lazy">
<details><summary>원본 영어 해설(정답 메타, 모델 입력 아님)</summary><p>{html.escape(p.get('commentary_en') or '')}</p></details></section>''')
toc = ''.join(f'<li><a href="#p{p["no"]}">#{p["no"]}</a> {html.escape(p["cell"])} · {p["gold"]["shot_count"]}구</li>' for p in D['points'])
page = f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>학습 포인트 오류 검토</title>
<style>:root{{--bg:#fafaf8;--fg:#1d1d1b;--mu:#6b6b66;--card:#fff;--ln:#d8d8d2;--hit:#c2410c;--r1:#2563eb;--ef:#059669;--tail:rgba(234,179,8,.18)}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151513;--fg:#ececea;--mu:#9a9a94;--card:#1f1f1c;--ln:#3a3a36;--tail:rgba(234,179,8,.15)}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1240px;padding:16px}}
.card{{background:var(--card);border:1px solid var(--ln);border-radius:8px;padding:14px;margin:18px 0}} h2{{margin:0;font-size:18px}} .sub,.cap,.muted{{color:var(--mu);font-size:13px}}
.row{{display:flex;gap:16px;flex-wrap:wrap}} video{{width:560px;max-width:100%;background:#000}} table{{border-collapse:collapse;font-size:14px;flex:1;min-width:300px}}
th{{text-align:left;color:var(--mu);font-weight:500;padding:3px 10px 3px 0;white-space:nowrap}} td{{padding:3px 0}} img{{width:100%;border-radius:4px}}
.ax{{stroke:var(--ln);stroke-width:2}} .hit{{fill:var(--hit)}} .bn{{fill:var(--mu)}} .r1{{stroke:var(--r1);stroke-width:2}} .ef{{stroke:var(--ef);stroke-width:2}} .tail{{fill:var(--tail)}} .lb{{fill:var(--mu);font-size:11px}}
ul{{columns:3;font-size:13px}} @media(max-width:700px){{ul{{columns:1}}}}</style></head><body>
<h1>TennisVL 학습 포인트 오류 검토 (24개)</h1>
<p class="muted">학습(train) 3,113 클립에서 랠리 길이 × 득점자 6칸 × 4개 층화 선정(seed 42, 경기당 1개). 공식 테스트·AF·검증 340 미사용.
학습 세트 저장 추론 기록이 없어 모델 예측은 표시하지 않음(새 GPU 추론 미실행). 오류 원인 입력: ../error_review_form.csv</p><ul>{toc}</ul>{''.join(cards)}</body></html>'''
(OUT / 'index.html').write_text(page); print('ok', len(D['points']))
