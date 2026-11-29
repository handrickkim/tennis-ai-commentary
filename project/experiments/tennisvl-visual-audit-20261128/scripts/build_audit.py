"""블라인드 검토 자료 생성(CPU). review/ = 공개(영상·입력 양식만), private/ = 판정 저장 후에만 서버 API 로 공개되는 주석·점수 전이·종료 프레임 띠.
스타일은 8773 검토 페이지(../tennisvl-decomposed-20261128/review/index.html)의 <style> 을 그대로 읽어 재사용."""
import json, os, re, sys
from collections import defaultdict
from pathlib import Path
import cv2
cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; R1 = EXP / 'tennisvl-qlora-20261128'; DEC = EXP / 'tennisvl-decomposed-20261128'
sys.path.insert(0, str(DEC / 'scripts')); import decompose as D  # noqa: E402
sel = json.loads((ROOT / 'results/selection.json').read_text())['points']
O = {json.loads(l)['clip_id']: json.loads(l) for l in open(DEC / 'results/intermediate_train.jsonl')}
gold = {json.loads(l)['clip_id']: json.loads(l) for l in open(R1 / 'data/train.jsonl')}
fm = json.loads((R1 / 'data/frame_manifest.json').read_text())['clips']
need = {p['match_id'] for p in sel}; bym = defaultdict(dict); raw = {}
for l in open(D.INT / 'meta/rallies_train.jsonl'):
    r = json.loads(l)
    if r['match_id'] in need: bym[r['match_id']][r['turn']] = r; raw[Path(r['video']).stem] = r
SIDE = lambda xy: '위쪽' if isinstance(xy, list) and len(xy) == 2 and xy[1] < 0 else '아래쪽' if isinstance(xy, list) and len(xy) == 2 else '?'
def strip(c, lh, out):   # 마지막 타구 −1초 ~ 클립 끝, 0.5초 간격 + 마지막 프레임(8773 페이지와 같은 형식)
    fps = fm[c]['source_fps']; n = fm[c]['source_frames']; T = n / fps; ts = []; t = max(0.0, lh - 1.0)
    while t < T - 1 / fps and len(ts) < 11: ts.append(t); t += 0.5
    ts.append((n - 1) / fps); cap = cv2.VideoCapture(str(R1 / 'data/clips' / f'{c}.mp4')); tiles = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, int(round(t * fps)))); ok, f = cap.read()
        if not ok: continue
        f = cv2.resize(f, (320, int(320 * f.shape[0] / f.shape[1]))); cv2.rectangle(f, (0, 0), (320, 22), (0, 0, 0), -1)
        cv2.putText(f, f'{t:.1f}s ({t - lh:+.1f} vs last hit)' if t < T - 1 / fps else f'{t:.1f}s CLIP END', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1); tiles.append(f)
    rows = [cv2.hconcat(tiles[k:k + 6] + [tiles[0] * 0] * (6 - len(tiles[k:k + 6]))) for k in range(0, len(tiles), 6)]
    cv2.imwrite(str(out), cv2.vconcat(rows), [cv2.IMWRITE_JPEG_QUALITY, 82]); return round(T, 2)
ann, blind = {}, []
for p in sel:
    c = p['clip_id']; r = raw[c]; m = r['meta']; rl = m['rally']; fps = fm[c]['source_fps']; t0 = int(c.rsplit('_', 2)[1]) / fps; o = O[c]; g = gold[c]
    nx = bym[p['match_id']].get(r['turn'] + 1); lh = rl[-1]['hit_timestamp_second'] - t0
    T = strip(c, lh, ROOT / 'private/strips' / f"{p['no']:02d}.jpg")
    sc = lambda mm: {k: mm['score_state'].get(k) for k in ('sets', 'games_in_current_set', 'points_in_current_game')}
    ann[p['no']] = {'no': p['no'], 'clip_id': c, 'match_id': p['match_id'], 'turn': r['turn'], 'server': m['score_state']['server'], 'returner': m['score_state']['returner'],
                    'server_side': SIDE(rl[0].get('hitter_pos_xy')), 'label_5fields': g['target'], 'label_winner_role': p['label_winner_role'], 'length_bucket': p['length_bucket'],
                    'point_outcome': m.get('point_outcome'), 'A_rule': o['A_rule'], 'C_score': o['C_score'], 'C_status': o['C_status'], 'subtype': o['it_outcome_subtype'],
                    'score_before': sc(m), 'score_next_turn': sc(nx['meta']) if nx else None, 'clip_len_s': T, 'last_hit_s': round(lh, 2),
                    'rally': [{'k': s['shot_index'] + 1, 't': round(s['hit_timestamp_second'] - t0, 2), 'hitter': s['hitter'], 'side': SIDE(s.get('hitter_pos_xy')), 'type': s['type'],
                               'wing': s['wing'], 'outcome': s['shot_outcome'], 'bounce_xy': s.get('bounce_pos_xy')} for s in rl], 'commentary_en': r.get('commentary_en')}
    blind.append({'no': p['no'], 'video': f"/video/{p['no']}"})
(ROOT / 'private/annotations.json').write_text(json.dumps(ann, ensure_ascii=False, indent=1))
(ROOT / 'private/videos.json').write_text(json.dumps({p['no']: str(R1 / 'data/clips' / f"{p['clip_id']}.mp4") for p in sel}, indent=1))
style = re.search(r'<style>(.*?)</style>', (DEC / 'review/index.html').read_text(), re.S)[1]
(ROOT / 'review/style_8773.css').write_text(style + '''
form.audit{display:grid;gap:8px;margin-top:10px} form.audit fieldset{border:1px solid var(--ln);border-radius:6px;padding:6px 10px} form.audit legend{color:var(--mu);font-size:13px}
form.audit label{margin-right:14px;white-space:nowrap} textarea{width:100%;min-height:48px;font:inherit;background:var(--bg);color:var(--fg);border:1px solid var(--ln);border-radius:4px}
button{font:inherit;padding:6px 14px;border-radius:6px;border:1px solid var(--ln);background:var(--card);color:var(--fg);cursor:pointer} button.primary{background:#1d4ed8;color:#fff;border-color:#1d4ed8}
button:disabled{opacity:.45;cursor:not-allowed} .status{font-size:13px;margin-left:8px} .saved{color:var(--ok)} .reveal{margin-top:12px;border-top:1px dashed var(--ln);padding-top:10px}
#prog{position:sticky;top:0;background:var(--bg);padding:6px 0;z-index:2;font-size:14px} .muted{color:var(--mu);font-size:13px}''')
print('ok', len(ann))
