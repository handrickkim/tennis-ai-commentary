"""라벨 의심 7건 + 추가 검토 _58464(#8) 블라인드 검수 자료(CPU, 읽기 전용). 출력: private/annotations.json, private/videos.json, private/prev_videos.json, results/selection.json
입력: serve-context/results/manual_review_7_label_suspects.csv(7건 순서 유지), r1-error-analysis/point_table.csv, serve-context/results/val_match_features.jsonl, r1 저장 예측, 원본 주석."""
import csv, json, os, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; R1 = EXP / 'tennisvl-qlora-20261128'; SC = EXP / 'tennisvl-serve-context-20261128'; EA = EXP / 'tennisvl-r1-error-analysis-20261128'
sel_out = ROOT / 'results/selection.json'
if sel_out.exists(): raise FileExistsError('선정 고정됨')
seven = list(csv.DictReader(open(SC / 'results/manual_review_7_label_suspects.csv', encoding='utf-8-sig')))
EXTRA = '20230905-M-US_Open-QF-Frances_Tiafoe-Ben_Shelton_58464_58552'
in7 = any(r['clip_id'] == EXTRA for r in seven)
cases = [(int(r['no']), r['clip_id'], '라벨 의심 7건(모델 오답·점수 변화와 모델 일치)') for r in seven]
if not in7: cases.append((8, EXTRA, '추가 검토 대상: 더블폴트 라벨이지만 해설은 두 번째 서브 에이스, 이전 클립 주석은 첫 서브 winner(해설은 네트)'))
PT = {r['clip_id']: r for r in csv.DictReader(open(EA / 'point_table.csv', encoding='utf-8-sig'))}
F = {json.loads(l)['clip_id']: json.loads(l) for l in open(SC / 'results/val_match_features.jsonl')}
P = {json.loads(l)['id']: json.loads(l) for l in open(R1 / 'results/eval/tvl_val__r1-epoch2.jsonl')}
val = {json.loads(l)['clip_id']: json.loads(l) for l in open(R1 / 'data/val.jsonl')}
man = json.loads((R1 / 'data/frame_manifest.json').read_text())['clips']
need = {val[c]['match_id'] for _, c, _ in cases}; bym = {}; raw = {}
for l in open(EXP / 'tennisvl-integration-20261127/meta/rallies_train.jsonl'):
    j = json.loads(l)
    if j['match_id'] in need: bym.setdefault(j['match_id'], {})[j['turn']] = j; raw[Path(j['video']).stem] = j
SIDE = lambda xy: '위쪽' if isinstance(xy, list) and len(xy) == 2 and xy[1] < 0 else '아래쪽' if isinstance(xy, list) and len(xy) == 2 else '?'
sc = lambda m: {k: m['score_state'].get(k) for k in ('sets', 'games_in_current_set', 'points_in_current_game')}
ann, vids, prev = {}, {}, {}
for no, c, why in cases:
    r = raw[c]; m = r['meta']; fps = man[c]['source_fps']; t0 = int(re.findall(r'_(\d+)_(\d+)$', c)[0][0]) / fps; pt = PT[c]; f = F[c]
    nx = bym[r['match_id']].get(r['turn'] + 1); pv = bym[r['match_id']].get(r['turn'] - 1)
    ann[no] = {'no': no, 'group': why, 'clip_id': c, 'match_id': r['match_id'], 'turn': r['turn'], 'server': m['score_state']['server'], 'returner': m['score_state']['returner'],
               'server_side': SIDE(m['rally'][0].get('hitter_pos_xy')), 'label_5fields': val[c]['target'], 'label_winner_role': pt['gold_role'],
               'r1_pred': P[c]['pred'], 'r1_pred_role': pt['pred_role'], 'r1_raw_output': P[c]['output'],
               'A_rule': pt['A_rule'], 'C_score': pt['C_score'], 'C_status': pt['C_status'], 'score_situation': pt['score_situation'], 'AD_to_deuce_contradiction': pt['AD_to_deuce_contradiction'],
               'score_before': sc(m), 'score_next_turn': sc(nx['meta']) if nx else None, 'point_outcome': m.get('point_outcome'),
               'rally': [{'k': s['shot_index'] + 1, 't': round(s['hit_timestamp_second'] - t0, 2), 'hitter': s['hitter'], 'side': SIDE(s.get('hitter_pos_xy')), 'type': s['type'], 'wing': s['wing'],
                          'outcome': s['shot_outcome'], 'bounce_xy': s.get('bounce_pos_xy')} for s in m['rally']],
               'commentary_en': r.get('commentary_en'), 'serve_context': {k: f.get(k) for k in ('context', 'serve_type', 'prev_clip', 'same_score', 'same_server', 'prev_is_first_serve_fault', 'gap_s', 'repeatable_state')},
               'prev_clip_annotation': None if not pv else {'clip_id': Path(pv['video']).stem, 'rally': [(s['hitter'], s['type'], s['shot_outcome']) for s in pv['meta']['rally']],
                                                            'point_outcome': pv['meta'].get('point_outcome'), 'score_before': sc(pv['meta']), 'commentary_en': pv.get('commentary_en')}}
    vids[no] = str(R1 / 'data/clips' / f'{c}.mp4'); assert os.path.exists(vids[no])
    if pv:
        pp = R1 / 'data/clips' / f"{Path(pv['video']).stem}.mp4"
        if pp.exists(): prev[no] = str(pp)
    ann[no]['prev_clip_video_local'] = no in prev
(ROOT / 'private/annotations.json').write_text(json.dumps(ann, ensure_ascii=False, indent=1))
(ROOT / 'private/videos.json').write_text(json.dumps(vids, indent=1)); (ROOT / 'private/prev_videos.json').write_text(json.dumps(prev, indent=1))
sel_out.write_text(json.dumps({'extra_58464_in_seven': in7, 'cases': [{'no': n, 'clip_id': c, 'group': g} for n, c, g in cases]}, ensure_ascii=False, indent=1))
print('cases', len(cases), '58464 in 7:', in7, 'prev local', sorted(prev))
