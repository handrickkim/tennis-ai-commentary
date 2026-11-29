"""Visual Evidence Audit 결과 분석(CPU, 읽기 전용). 출력: analysis/audit_cases.csv, analysis/audit_stats.json
판정 버전: '최초 블라인드'(각 사례 첫 저장)와 '최종 블라인드'(주석 공개 전 마지막 저장 — 이번에는 공개 0건이므로 최종 저장 = 공개 전).
득점자 비교 분모: 사람이 서버/리시버로 판정한 사례만(판단 불가 제외)."""
import csv, json
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; R1 = EXP / 'tennisvl-qlora-20261128'
sel = {p['no']: p for p in json.loads((ROOT / 'results/selection.json').read_text())['points']}
ann = {int(k): v for k, v in json.loads((ROOT / 'private/annotations.json').read_text()).items()}
log = [json.loads(l) for l in open(ROOT / 'results/judgments_log.jsonl')]
rev = [json.loads(l) for l in open(ROOT / 'results/reveal_log.jsonl')] if (ROOT / 'results/reveal_log.jsonl').exists() else []
csvrows = list(csv.DictReader(open(ROOT / 'results/visual_audit.csv', encoding='utf-8-sig')))
K = ['winner', 'decidable_from_video', 'last_shot_visible', 'landing_or_net_visible', 'point_end_included', 'technical_result', 'reason']
by = defaultdict(list)
for r in log: by[r['no']].append(r)
integ = {'csv_rows': len(csvrows), 'csv_filled': sum(bool(r['winner']) for r in csvrows), 'csv_duplicate_no': len(csvrows) - len({r['no'] for r in csvrows}),
         'missing_no': sorted(set(range(1, 31)) - {int(r['no']) for r in csvrows if r['winner']}), 'log_saves': len(log), 'cases_in_log': len(by),
         'saves_after_reveal': sum(r['saved_after_reveal'] for r in log), 'reveal_events': len(rev),
         'csv_matches_log_latest': all(r['winner'] == by[int(r['no'])][-1]['winner'] and r['point_end_included'] == by[int(r['no'])][-1]['point_end_included'] for r in csvrows),
         'cases_with_multiple_saves': sum(len(v) > 1 for v in by.values()),
         'field_changes_first_to_final': dict(Counter(k for v in by.values() for k in K[:-1] if v[0][k] != v[-1][k])),
         'winner_ever_changed': sum(len({x['winner'] for x in v}) > 1 for v in by.values()),
         'selection_ids_match': all(by[n][-1]['clip_id'] == sel[n]['clip_id'] for n in sel)}
role_k = {'서버': 'server', '리시버': 'returner'}
def rows_for(version):
    out = []
    for n in sorted(sel):
        j = by[n][0] if version == 'first' else by[n][-1]; a = ann[n]
        h = role_k.get(j['winner'])
        seen = {'last': j['last_shot_visible'], 'land': j['landing_or_net_visible'], 'end': j['point_end_included'], 'dec': j['decidable_from_video']}
        cue = '구분 불가(직접 경기 동작 외 단서 사용 여부를 기록하지 않음)'
        if '라켓 프레임' in j['reason'] or '아웃' in j['reason'] or '폴트' in j['reason']: cue = '경기 동작(이유 기술)'
        out.append({'no': n, 'clip_id': a['clip_id'], 'length_bucket': a['length_bucket'], 'shot_count': a['label_5fields']['shot_count'], 'subtype': a['subtype'],
                    'label_winner_role': a['label_winner_role'], 'human_winner': j['winner'], 'human_role': h or '판단 불가',
                    'human_eq_label': None if h is None else h == a['label_winner_role'], 'decidable_from_video': seen['dec'], 'last_shot_visible': seen['last'],
                    'landing_or_net_visible': seen['land'], 'point_end_included': seen['end'], 'technical_result': j['technical_result'],
                    'label_end_phase': a['label_5fields']['end_phase'], 'end_minus_last_hit_s': round(a['clip_len_s'] - a['last_hit_s'], 2),
                    'non_play_cue': cue, 'reason': j['reason'], 'versions': len(by[n])})
    return out
def pct(a, b): return f'{a}/{b} ({a / b:.1%})' if b else f'{a}/0'
def stats(R):
    dec = [r for r in R if r['human_role'] != '판단 불가']; s = {}
    s['winner_decided'] = pct(len(dec), len(R)); s['decidable_from_video=가능'] = pct(sum(r['decidable_from_video'] == '가능' for r in R), len(R))
    s['human_vs_label(판단 사례만)'] = pct(sum(r['human_eq_label'] for r in dec), len(dec))
    for role in ('server', 'returner'):
        g = [r for r in R if r['label_winner_role'] == role]; d = [r for r in g if r['human_role'] != '판단 불가']
        s[f'label={role}: 판단 가능'] = pct(len(d), len(g)); s[f'label={role}: 일치(판단 사례)'] = pct(sum(r['human_eq_label'] for r in d), len(d))
    for b in ('1-2', '3-4', '5+'):
        g = [r for r in R if r['length_bucket'] == b]; d = [r for r in g if r['human_role'] != '판단 불가']
        s[f'{b}구: 판단 가능'] = pct(len(d), len(g)); s[f'{b}구: 일치(판단 사례)'] = pct(sum(r['human_eq_label'] for r in d), len(d))
        s[f'{b}구: 종료 장면 포함'] = pct(sum(r['point_end_included'] == '포함' for r in g), len(g))
    s['last_shot_visible'] = dict(Counter(r['last_shot_visible'] for r in R)); s['landing_or_net_visible'] = dict(Counter(r['landing_or_net_visible'] for r in R))
    s['point_end_included'] = dict(Counter(r['point_end_included'] for r in R)); s['technical_result'] = dict(Counter(r['technical_result'] for r in R))
    s['landing_or_net_seen(착지 또는 네트)'] = pct(sum(r['landing_or_net_visible'] in ('착지 보임', '네트 접촉 보임') for r in R), len(R))
    # 조건부: 착지/네트 보임 여부에 따른 판단 가능률
    for k, cond in (('착지·네트 보임', lambda r: r['landing_or_net_visible'] in ('착지 보임', '네트 접촉 보임')), ('착지·네트 안 보임/불확실', lambda r: r['landing_or_net_visible'] not in ('착지 보임', '네트 접촉 보임'))):
        g = [r for r in R if cond(r)]; s[f'판단 가능 | {k}'] = pct(sum(r['human_role'] != '판단 불가' for r in g), len(g))
    for k in ('포함', '미포함', '불확실'):
        g = [r for r in R if r['point_end_included'] == k]
        if g: s[f'판단 가능 | 종료 장면 {k}'] = pct(sum(r['human_role'] != '판단 불가' for r in g), len(g))
    s['종료 장면 미포함인데 득점자 판단'] = [r['no'] for r in R if r['point_end_included'] != '포함' and r['human_role'] != '판단 불가']
    s['판단 불가 사례'] = [(r['no'], r['length_bucket'], r['reason']) for r in R if r['human_role'] == '판단 불가']
    s['불일치 사례'] = [r['no'] for r in dec if not r['human_eq_label']]
    return s
RF, RL = rows_for('first'), rows_for('final')
# 모델 저장 예측 존재 여부(학습 클립 — r1 저장 예측은 검증·기타 평가 세트만)
ids = {sel[n]['clip_id'] for n in sel}; found = {}
for f in sorted((R1 / 'results/eval').glob('*.jsonl')) + sorted((EXP / 'tennisvl-endfocus-20261128/results/eval').glob('*.jsonl')):
    hit = sum(json.loads(l).get('id') in ids for l in open(f))
    found[f.name] = hit
out = {'integrity': integ, 'stats_final_blind(주 분석)': stats(RL), 'stats_first_blind(민감도)': stats(RF), 'saved_model_predictions_for_these_30': found,
       'sample_note': '표본은 랠리 규칙=점수 전이 일치 클립만(라벨 신뢰 높음), 층화 30개 — 전체 학습 데이터의 대표 표본 아님. 득점자 판정 분모는 사람이 판정한 사례만.'}
(ROOT / 'analysis').mkdir(exist_ok=True)
(ROOT / 'analysis/audit_stats.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
with open(ROOT / 'analysis/audit_cases.csv', 'w', newline='', encoding='utf-8-sig') as f:
    cols = list(RL[0]) + ['first_point_end_included', 'first_landing_or_net_visible']
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for a, b in zip(RL, RF): w.writerow({**a, 'first_point_end_included': b['point_end_included'], 'first_landing_or_net_visible': b['landing_or_net_visible']})
print(json.dumps(out, ensure_ascii=False, indent=1))
