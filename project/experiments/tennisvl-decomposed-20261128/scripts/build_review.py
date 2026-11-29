"""사람 검토 24사례(r1 학습 3,113 중 — 클립이 로컬에 있는 것만): 불일치 12 + 일치 대조 6 + 점수로 판단 불가 6. seed 42, 경기당 1개.
출력: review/index.html, review/strips/*.jpg, review/clips/(심볼릭 링크), review/cases.json, decomposed_review_form.csv"""
import csv, html, json, os, random, sys
from collections import defaultdict
from pathlib import Path
import cv2
cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE)); import decompose as D  # noqa: E402
OUT = ROOT / 'review'; (OUT / 'strips').mkdir(parents=True, exist_ok=True); (OUT / 'clips').mkdir(exist_ok=True)
O = [json.loads(l) for l in open(ROOT / 'results/intermediate_train.jsonl')]
MM = {r['clip_id']: r for r in csv.DictReader(open(ROOT / 'results/mismatch_cases.csv', encoding='utf-8-sig'))}
UN = {r['clip_id']: r for r in csv.DictReader(open(ROOT / 'results/unknown_cases_r1.csv', encoding='utf-8-sig'))}
sp = json.loads((D.R1 / 'data/split.json').read_text()); TR = set(sp['train_matches'])
raw = {}; bym = defaultdict(dict)
for l in open(D.INT / 'meta/rallies_train.jsonl'):
    r = json.loads(l)
    if r['match_id'] in TR: raw[Path(r['video']).stem] = r; bym[r['match_id']][r['turn']] = r
fm = json.loads((D.R1 / 'data/frame_manifest.json').read_text())['clips']
R1 = [o for o in O if o['in_r1_train']]
plan = [  # (그룹, 조건, 개수)
    ('불일치: 오류인데 바운스 코트 안', lambda o: o['clip_id'] in MM and 'error_but_bounce_in' in MM[o['clip_id']]['evidence'], 3),
    ('불일치: 위너인데 바운스 밖', lambda o: o['clip_id'] in MM and 'winner_but_bounce_out' in MM[o['clip_id']]['evidence'], 3),
    ('불일치: 주변 점수 도약', lambda o: o['clip_id'] in MM and 'neighbor_score_jump' in MM[o['clip_id']]['evidence'] and 'bounce' not in MM[o['clip_id']]['evidence'], 2),
    ('불일치: 주석 근거 없음', lambda o: o['clip_id'] in MM and MM[o['clip_id']]['evidence'].startswith('no_annotation'), 4),
    ('일치 대조: 에이스·서비스 위너', lambda o: o['C_score'] == o['A_rule'] and o['it_outcome_subtype'] == 'ace_or_service_winner', 1),
    ('일치 대조: 더블폴트', lambda o: o['C_score'] == o['A_rule'] and o['it_outcome_subtype'] == 'double_fault', 1),
    ('일치 대조: 랠리 위너', lambda o: o['C_score'] == o['A_rule'] and o['it_outcome_subtype'] == 'rally_winner', 1),
    ('일치 대조: 네트 실수', lambda o: o['C_score'] == o['A_rule'] and o['it_outcome_subtype'] == 'rally_error_net', 1),
    ('일치 대조: 아웃 실수', lambda o: o['C_score'] == o['A_rule'] and o['it_outcome_subtype'] == 'rally_error_out', 1),
    ('일치 대조: 리턴 실수', lambda o: o['C_score'] == o['A_rule'] and o['it_outcome_subtype'] == 'return_error', 1),
    ('판단 불가: 사이 포인트 누락', lambda o: o['clip_id'] in UN and UN[o['clip_id']]['cause'].startswith('missing'), 3),
    ('판단 불가: 점수 그대로', lambda o: o['clip_id'] in UN and UN[o['clip_id']]['cause'].startswith('score_unchanged'), 2),
    ('판단 불가: 점수 비일관', lambda o: o['clip_id'] in UN and UN[o['clip_id']]['cause'].startswith('score_inconsistent'), 1)]
rng = random.Random(42); used = set(); picked = []
for name, cond, k in plan:
    pool = [o for o in R1 if cond(o)]; rng.shuffle(pool); got = 0
    for o in pool:
        if got == k: break
        if o['match_id'] in used: continue
        picked.append((name, o)); used.add(o['match_id']); got += 1
SIDE = lambda xy: '위쪽' if xy and isinstance(xy, list) and xy[1] < 0 else '아래쪽' if xy and isinstance(xy, list) else '?'
def sc(m):
    s = m['score_state']; return f"세트 {s.get('sets')} · 게임 {s.get('games_in_current_set')} · 포인트 {s.get('points_in_current_game')}"
cases = []
for i, (grp, o) in enumerate(picked, 1):
    c = o['clip_id']; r = raw[c]; m = r['meta']; rl = m['rally']; fps = fm[c]['source_fps']; n = fm[c]['source_frames']; T = n / fps
    t0 = int(c.rsplit('_', 2)[1]) / fps; srv_side = SIDE(rl[0].get('hitter_pos_xy')); opp = {'위쪽': '아래쪽', '아래쪽': '위쪽'}.get(srv_side, '?')
    pos = lambda role: srv_side if role == 'server' else opp if role == 'returner' else '판단 불가'
    nx = bym[o['match_id']].get(o['turn'] + 1); pv = bym[o['match_id']].get(o['turn'] - 1)
    lh = rl[-1]['hit_timestamp_second'] - t0; ts = []; t = max(0.0, lh - 1.0)
    while t < T - 1 / fps and len(ts) < 11: ts.append(t); t += 0.5
    ts.append((n - 1) / fps); cap = cv2.VideoCapture(str(D.R1 / 'data/clips' / f'{c}.mp4')); tiles = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, int(round(t * fps)))); ok, f = cap.read()
        if not ok: continue
        f = cv2.resize(f, (320, int(320 * f.shape[0] / f.shape[1]))); cv2.rectangle(f, (0, 0), (320, 22), (0, 0, 0), -1)
        cv2.putText(f, f'{t:.1f}s ({t - lh:+.1f} vs last hit)' if t < T - 1 / fps else f'{t:.1f}s CLIP END', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1); tiles.append(f)
    rows = [cv2.hconcat(tiles[k:k + 6] + [tiles[0] * 0] * (6 - len(tiles[k:k + 6]))) for k in range(0, len(tiles), 6)]
    cv2.imwrite(str(OUT / 'strips' / f'{i:02d}.jpg'), cv2.vconcat(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
    v = OUT / 'clips' / f'{c}.mp4'
    if not v.exists(): os.symlink(D.R1 / 'data/clips' / f'{c}.mp4', v)
    cases.append({'no': i, 'group': grp, 'clip_id': c, 'match_id': o['match_id'], 'turn': o['turn'], 'server': m['score_state']['server'], 'returner': m['score_state']['returner'],
                  'server_side': srv_side, 'score_before': sc(m), 'score_next_turn': sc(nx['meta']) if nx else '경기 마지막 turn', 'C_status': o['C_status'],
                  'next_turn_point_outcome': nx['meta'].get('point_outcome') if nx else None, 'prev_turn_point_outcome': pv['meta'].get('point_outcome') if pv else None,
                  'rally': [{'k': s['shot_index'] + 1, 't': round(s['hit_timestamp_second'] - t0, 2), 'hitter': s['hitter'], 'side': SIDE(s.get('hitter_pos_xy')), 'type': s['type'], 'wing': s['wing'],
                             'outcome': s['shot_outcome'], 'bounce_xy': s.get('bounce_pos_xy')} for s in rl],
                  'subtype': o['it_outcome_subtype'], 'last_hitter_role': o['it_last_hitter_role'], 'last_outcome': o['it_last_outcome'],
                  'A_rule': o['A_rule'], 'A_side': pos(o['A_rule']), 'C_score': o['C_score'], 'C_side': pos(o['C_score']) if o['C_score'] else '판단 불가',
                  'evidence': MM.get(c, {}).get('evidence') or UN.get(c, {}).get('cause') or '-', 'clip_len_s': round(T, 2), 'last_hit_s': round(lh, 2),
                  'commentary_en': r.get('commentary_en'), 'video': str(D.R1 / 'data/clips' / f'{c}.mp4'), 'strip': f'strips/{i:02d}.jpg'})
(OUT / 'cases.json').write_text(json.dumps(cases, ensure_ascii=False, indent=1))
cols = ['no', 'group', 'clip_id', 'server', 'returner', 'server_side', 'subtype', 'A_rule_side(랠리 주석 규칙)', 'C_score_side(점수 전이)', 'evidence', 'video_path',
        '입력_실제마지막타구선수(위쪽/아래쪽/불명)', '입력_실제결과(위너/아웃/네트/강제실수/비강제실수/서브폴트/불명)', '입력_실제득점자(위쪽/아래쪽/불명)',
        '입력_틀린주석(랠리/점수/둘다/없음/불명)', '입력_종료장면포함(Y/N/부분)', '입력_메모']
with open(ROOT / 'decomposed_review_form.csv', 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f); w.writerow(cols)
    for x in cases: w.writerow([x['no'], x['group'], x['clip_id'], x['server'], x['returner'], x['server_side'], x['subtype'], x['A_side'], x['C_side'], x['evidence'], x['video']] + [''] * 6)
# HTML
def card(x):
    rows = ''.join(f"<tr><td>{s['k']}</td><td>{s['t']}</td><td>{html.escape(s['hitter'])} ({s['side']})</td><td>{s['type']}</td><td>{s['wing']}</td><td><b>{s['outcome']}</b></td><td>{html.escape(str(s['bounce_xy']))}</td></tr>" for s in x['rally'])
    tag = 'bad' if x['group'].startswith('불일치') else 'ok' if x['group'].startswith('일치') else 'unk'
    return f'''<section class="card" id="c{x['no']}"><h2>#{x['no']} <span class="tag {tag}">{html.escape(x['group'])}</span></h2><p class="sub">{html.escape(x['clip_id'])} · turn {x['turn']}</p>
<div class="row"><video controls preload="metadata" src="clips/{html.escape(x['clip_id'])}.mp4"></video><table class="kv">
<tr><th>서버</th><td>{html.escape(x['server'])} ({x['server_side']})</td></tr><tr><th>리시버</th><td>{html.escape(x['returner'])}</td></tr>
<tr><th>포인트 전 점수</th><td>{html.escape(x['score_before'])}</td></tr><tr><th>다음 turn 점수</th><td>{html.escape(x['score_next_turn'])}</td></tr>
<tr><th>A 랠리 규칙</th><td><b>{x['A_side']}</b> 득점 ({x['subtype']}; 마지막 타구 {x['last_hitter_role']} / {x['last_outcome']})</td></tr>
<tr><th>C 점수 전이</th><td><b>{x['C_side']}</b> 득점 ({x['C_status']})</td></tr><tr><th>의심 근거</th><td>{html.escape(x['evidence'])}</td></tr>
<tr><th>앞/뒤 turn 결과</th><td class="mu">{html.escape(str(x['prev_turn_point_outcome']))} / {html.escape(str(x['next_turn_point_outcome']))}</td></tr>
<tr><th>클립 / 마지막 타구</th><td>{x['clip_len_s']}s / {x['last_hit_s']}s</td></tr></table></div>
<table class="rl"><tr><th>#</th><th>시각(s)</th><th>타구 선수(위치)</th><th>type</th><th>wing</th><th>shot_outcome</th><th>bounce_xy(m)</th></tr>{rows}</table>
<img src="{x['strip']}" alt="종료 구간 #{x['no']}" loading="lazy"><details><summary>원본 영어 해설(주석 텍스트)</summary><p>{html.escape(x['commentary_en'] or '')}</p></details></section>'''
toc = ''.join(f'<li><a href="#c{x["no"]}">#{x["no"]}</a> {html.escape(x["group"])}</li>' for x in cases)
page = f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>득점자 분해 검토</title><style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--mu:#6b6b66;--card:#fff;--ln:#d8d8d2;--bad:#b91c1c;--ok:#047857;--unk:#a16207}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151513;--fg:#ececea;--mu:#9a9a94;--card:#1f1f1c;--ln:#3a3a36;--bad:#f87171;--ok:#34d399;--unk:#fbbf24}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1240px;padding:16px}} .card{{background:var(--card);border:1px solid var(--ln);border-radius:8px;padding:14px;margin:18px 0}}
h2{{margin:0;font-size:18px}} .sub,.mu{{color:var(--mu);font-size:13px}} .tag{{font-size:13px;font-weight:600;padding:2px 8px;border-radius:10px;border:1px solid}} .bad{{color:var(--bad)}} .ok{{color:var(--ok)}} .unk{{color:var(--unk)}}
.row{{display:flex;gap:16px;flex-wrap:wrap}} video{{width:560px;max-width:100%;background:#000}} table{{border-collapse:collapse;font-size:14px}} .kv{{flex:1;min-width:300px}}
.kv th{{text-align:left;color:var(--mu);font-weight:500;padding:3px 10px 3px 0;white-space:nowrap}} .rl{{margin:10px 0;width:100%;overflow-x:auto;display:block}} .rl td,.rl th{{border-bottom:1px solid var(--ln);padding:3px 8px;text-align:left;font-size:13px}}
img{{width:100%;border-radius:4px}} ul{{columns:3;font-size:13px}} @media(max-width:700px){{ul{{columns:1}}}}</style></head><body>
<h1>득점자 단계 분해 — 사람 검토 24사례</h1><p class="mu">r1 학습 3,113 클립 중 선정(seed 42, 경기당 1개). A = 마지막 타구 선수·결과 규칙(= 현재 정답 라벨과 동일), C = 다음 turn 점수 전이.
정답은 수정하지 않음. 판단 입력: ../decomposed_review_form.csv. 검증 340·공식 테스트·AF 미사용.</p><ul>{toc}</ul>{''.join(card(x) for x in cases)}</body></html>'''
(OUT / 'index.html').write_text(page)
from collections import Counter
print(len(cases), Counter(x['group'].split(':')[0] for x in cases), 'matches', len({x['match_id'] for x in cases}))
