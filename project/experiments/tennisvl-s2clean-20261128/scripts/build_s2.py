"""S2 학습 데이터 생성 + 학습 전 정합성 검증(CPU). 입력은 읽기 전용: r1 data/train.jsonl, ../tennisvl-decomposed-h24-20261128/results/refine_candidates_r1train.csv
규칙: H_confirmed_relabel 9 → point_winner 만 제안 라벨로 교체 / H_excluded 2, pattern_relabel_pending 39, mismatch_exclude_pending 75 → 제외 / 나머지 원본 그대로(순서 유지).
출력: data/train.jsonl, data/s2_changes.json, results/s2_precheck.json"""
import csv, hashlib, json
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; R1 = EXP / 'tennisvl-qlora-20261128'; H24 = EXP / 'tennisvl-decomposed-h24-20261128'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows = [json.loads(l) for l in open(R1 / 'data/train.jsonl')]
cand = list(csv.DictReader(open(H24 / 'results/refine_candidates_r1train.csv', encoding='utf-8-sig')))
chk = {}
ids = [r['clip_id'] for r in rows]; cid = [c['clip_id'] for c in cand]
chk['r1_train_unique'] = len(ids) == len(set(ids)) == 3113
chk['candidate_ids_unique(중복 적용 없음)'] = len(cid) == len(set(cid))
chk['candidate_ids_all_in_r1_train(누락·외부 없음)'] = set(cid) <= set(ids)
cnt = Counter(c['action'] for c in cand); chk['action_counts'] = dict(cnt)
chk['action_counts_expected'] = cnt == Counter({'H_confirmed_relabel': 9, 'H_confirmed_keep': 13, 'H_excluded': 2, 'pattern_relabel_pending': 39, 'mismatch_exclude_pending': 75})
EXCL = {'H_excluded', 'pattern_relabel_pending', 'mismatch_exclude_pending'}
excl = {c['clip_id'] for c in cand if c['action'] in EXCL}; rel = {c['clip_id']: c for c in cand if c['action'] == 'H_confirmed_relabel'}
chk['relabel_and_exclude_disjoint'] = not (excl & set(rel))
by = {r['clip_id']: r for r in rows}; conflicts = []
for c in cand:  # 원래 라벨 기록과 실제 r1 라벨 일치 확인
    if by[c['clip_id']]['target']['point_winner'] != c['orig_point_winner']: conflicts.append(('orig_mismatch', c['clip_id']))
for k, c in rel.items():
    t = by[k]['target']
    if c['proposed_point_winner'] == t['point_winner']: conflicts.append(('relabel_noop', k))
    if c['proposed_point_winner'] not in ('위쪽', '아래쪽'): conflicts.append(('bad_proposed', k))
    # 다른 필드와의 논리 충돌: 1구(서브 종료) 또는 2구 리턴 종료는 결과가 end_phase/last_shot 에 묶여 있어 득점자 변경 시 충돌
    if t['shot_count'] <= 2 or t['end_phase'] == '서브 종료' or t['last_shot'] == '서브': conflicts.append(('field_conflict_serve_end', k))
chk['label_conflicts'] = conflicts
out, changes = [], []
for r in rows:
    k = r['clip_id']
    if k in excl: changes.append({'clip_id': k, 'op': 'exclude', 'reason': next(c['action'] for c in cand if c['clip_id'] == k)}); continue
    if k in rel:
        r = json.loads(json.dumps(r)); old = r['target']['point_winner']; new = rel[k]['proposed_point_winner']
        r['target']['point_winner'] = new
        r['winner_name'] = r['server_name'] if new == r['target']['server'] else r['returner_name']
        r['label_note'] = {'point_winner_from': old, 'point_winner_to': new, 'source': rel[k]['source'], 'other_fields': '변경 없음(shot_count≥3·랠리 종료 → 득점자와 논리 충돌 없음)'}
        changes.append({'clip_id': k, 'op': 'relabel_point_winner', 'from': old, 'to': new, 'source': rel[k]['source']})
    out.append(r)
chk['n_train'] = len(out); chk['n_train_expected_2997'] = len(out) == 2997
# 수정 사례 외 필드 불변 확인
orig = {r['clip_id']: r for r in rows}
chk['unchanged_fields_except_relabel'] = all((r['target'] == orig[r['clip_id']]['target']) or (r['clip_id'] in rel and {k: v for k, v in r['target'].items() if k != 'point_winner'} == {k: v for k, v in orig[r['clip_id']]['target'].items() if k != 'point_winner'}) for r in out)
chk['order_preserved'] = [r['clip_id'] for r in out] == [i for i in ids if i not in excl]
val = {json.loads(l)['clip_id'] for l in open(R1 / 'data/val.jsonl')}; sp = json.loads((R1 / 'data/split.json').read_text())
chk['val_overlap'] = len({r['clip_id'] for r in out} & val); chk['val_match_overlap'] = len({r['match_id'] for r in out} & set(sp['val_matches']))
man = json.loads((R1 / 'data/frame_manifest.json').read_text())['clips']; chk['all_have_frames'] = all(r['clip_id'] in man for r in out)
sw = lambda rr: round(sum(r['target']['point_winner'] == r['target']['server'] for r in rr) / len(rr), 4)
chk['server_win_rate'] = {'r1': sw(rows), 's2': sw(out)}
chk['shot_bucket'] = {'r1': dict(Counter('1-2' if r['target']['shot_count'] <= 2 else '3-4' if r['target']['shot_count'] <= 4 else '5+' for r in rows)),
                      's2': dict(Counter('1-2' if r['target']['shot_count'] <= 2 else '3-4' if r['target']['shot_count'] <= 4 else '5+' for r in out))}
chk['matches'] = {'r1': len({r['match_id'] for r in rows}), 's2': len({r['match_id'] for r in out})}
chk['excluded_per_match_max'] = max(Counter(by[k]['match_id'] for k in excl).values())
chk['steps_estimate(grad_accum 4)'] = {'r1': 1558, 's2': f'약 {round(2997 * 2 / 4)}'}
chk['inputs_sha256'] = {'r1_train': sha(R1 / 'data/train.jsonl'), 'refine_csv': sha(H24 / 'results/refine_candidates_r1train.csv'), 'frame_manifest': sha(R1 / 'data/frame_manifest.json')}
ok = all(chk[k] for k in ('r1_train_unique', 'candidate_ids_unique(중복 적용 없음)', 'candidate_ids_all_in_r1_train(누락·외부 없음)', 'action_counts_expected', 'relabel_and_exclude_disjoint',
                          'n_train_expected_2997', 'unchanged_fields_except_relabel', 'order_preserved', 'all_have_frames')) and not conflicts and chk['val_overlap'] == 0 and chk['val_match_overlap'] == 0
chk['PASS'] = ok
dst = ROOT / 'data/train.jsonl'
if dst.exists(): raise FileExistsError('기존 결과 보존')
if ok:
    dst.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out)); chk['s2_train_sha256'] = sha(dst)
(ROOT / 'data/s2_changes.json').write_text(json.dumps(changes, ensure_ascii=False, indent=1))
(ROOT / 'results/s2_precheck.json').write_text(json.dumps(chk, ensure_ascii=False, indent=1)); print(json.dumps(chk, ensure_ascii=False, indent=1))
