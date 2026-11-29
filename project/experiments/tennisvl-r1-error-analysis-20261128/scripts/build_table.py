"""r1/epoch2 검증 340 저장 예측 + 원본 주석 → 포인트별 분석 표(CPU, 읽기 전용, GPU·추론 없음). 출력: point_table.csv
재사용: decomposed/decompose.py(중간 정답·rule_winner·점수 전이), bounce-sampling/common.py(times)."""
import csv, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; R1 = EXP / 'tennisvl-qlora-20261128'
sys.path.insert(0, str(EXP / 'tennisvl-decomposed-20261128/scripts')); import decompose as D  # noqa: E402
sys.path.insert(0, str(EXP / 'tennisvl-bounce-sampling-20261128/scripts')); import common as C  # noqa: E402
P = {json.loads(l)['id']: json.loads(l) for l in open(R1 / 'results/eval/tvl_val__r1-epoch2.jsonl')}
val = {json.loads(l)['clip_id']: json.loads(l) for l in open(R1 / 'data/val.jsonl')}
man = json.loads((R1 / 'data/frame_manifest.json').read_text())['clips']
sp = json.loads((R1 / 'data/split.json').read_text()); VA = set(sp['val_matches']); bym = {}; raw = {}
for l in open(D.INT / 'meta/rallies_train.jsonl'):
    r = json.loads(l)
    if r['match_id'] in VA: bym.setdefault(r['match_id'], {})[r['turn']] = r; raw[Path(r['video']).stem] = r
assert set(P) == set(val) and len(P) == 340
END = {'ace_or_service_winner': '서브 득점(에이스·서비스 위너 구분 불가)', 'double_fault': '더블폴트', 'rally_error_out': '아웃(바운스 좌표 코트 밖)',
       'rally_error_net': '네트(바운스 자기 코트)', 'return_error': '리턴 실수(아웃·네트 위치 불명)', 'return_winner': '리턴 위너', 'rally_winner': '랠리 위너',
       'rally_error_no_bounce': '기타 실수(바운스 주석 없음)', 'rally_error_bounce_in': '기타 실수(바운스 코트 안 — 판별 불가)'}
def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None
rows = []
for c, v in val.items():
    p = P[c]; g = v['target']; r = raw[c]; m = r['meta']; rl = m['rally']; it = D.intermediate(m); A = D.rule_winner(it)
    nx = bym[v['match_id']].get(r['turn'] + 1); w, cst = D.score_winner(m, nx['meta']) if nx else (None, 'last_turn_of_match')
    Cr = None if w is None else ('server' if w == m['score_state']['server'] else 'returner')
    st = D.state(m); pts = {st['S'][2], st['R'][2]}
    sit = 'tiebreak' if st['S'][1] == st['R'][1] >= 6 else 'deuce' if pts == {'40'} else 'AD' if 'AD' in pts else 'game_point' if '40' in pts else 'other'
    ad_deuce = False
    if nx and sit == 'AD':
        b = D.state(nx['meta']); owner = 'server' if st['S'][2] == 'AD' else 'returner'
        ad_deuce = (b['S'][2], b['R'][2]) == ('40', '40') and A == owner
    fps = man[c]['source_fps']; n = man[c]['source_frames']; T = n / fps; t0 = int(re.findall(r'_(\d+)_(\d+)$', c)[0][0]) / fps
    lh = rl[-1]['hit_timestamp_second'] - t0; bt = num(rl[-1].get('bounce_timestamp_second')); bt = None if bt is None else bt - t0
    bxy = rl[-1].get('bounce_pos_xy'); bxy = bxy if isinstance(bxy, list) and len(bxy) == 2 else None
    ft = C.times(man[c]); berr = None if bt is None else min(abs(x - bt) for x in ft)
    gr = 'server' if g['point_winner'] == g['server'] else 'returner'; pw = p['pred'].get('point_winner')
    pr = None if pw not in ('위쪽', '아래쪽') else ('server' if pw == g['server'] else 'returner')
    rows.append({'clip_id': c, 'match_id': v['match_id'], 'shot_count': g['shot_count'], 'len_bucket': '1-2' if g['shot_count'] <= 2 else '3-4' if g['shot_count'] <= 4 else '5+',
                 'gold_server': g['server'], 'gold_point_winner': g['point_winner'], 'gold_role': gr, 'pred_point_winner': pw, 'pred_role': pr, 'correct': pr == gr,
                 'error_direction': '' if pr == gr else f'{gr}→{pr}', 'pred_server': p['pred'].get('server'), 'pred_shot_count': p['pred'].get('shot_count'),
                 'pred_end_phase': p['pred'].get('end_phase'), 'gold_end_phase': g['end_phase'], 'pred_last_shot': p['pred'].get('last_shot'), 'gold_last_shot': g['last_shot'],
                 'end_type': END.get(it.get('outcome_subtype'), '구분 불가'), 'last_hitter_role': it.get('last_hitter_role'), 'last_shot_outcome(기술)': it.get('last_outcome'),
                 'A_rule': A, 'gold_eq_A': A == gr, 'C_score': Cr or 'undecided', 'C_status': cst, 'score_situation': sit, 'AD_to_deuce_contradiction': ad_deuce,
                 'label_status': ('C_undecided' if Cr is None else 'A=C' if Cr == gr else 'A≠C'), 'pred_eq_C': (pr == Cr) if Cr else '',
                 'clip_len_s': round(T, 2), 'last_hit_s': round(lh, 2), 'end_minus_last_hit_s': round(T - lh, 2), 'bounce_annotated': bt is not None,
                 'bounce_s': '' if bt is None else round(bt, 2), 'bounce_after_last_hit_s': '' if bt is None else round(bt - lh, 2),
                 'bounce_xy': '' if bxy is None else json.dumps(bxy), 'uniform_bounce_err_s': '' if berr is None else round(berr, 3),
                 'uniform_bounce_within_0.08': '' if berr is None else berr <= 0.08, 'n_frames': len(ft)})
with open(ROOT / 'point_table.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), sum(r['correct'] for r in rows), sum(r['gold_eq_A'] for r in rows))
