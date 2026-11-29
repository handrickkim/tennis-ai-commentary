"""124개 라벨(v3 view)에서 '서브 종료 여부'를 일관되게 도출할 수 있는지 점검(읽기만, GPU 없음).
서브 종료 = finish_type ∈ {서브 에이스, 서비스 위너, 더블폴트}. 이 정의가 다른 필드(shot_count, rally_shot_count,
serve_attempts, shot_sequence, point_winner)와 모순 없는지 확인한다. 출력: results/label_audit.json
"""
from __future__ import annotations
import hashlib, json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIEW = HERE.parent / 'mm-retrain-prep-20261124/data/mm_events_v3_view.jsonl'
EXCL = set(json.loads((HERE.parent / 'mm-retrain-prep-20261124/config.json').read_text())['excluded_clips'])
SERVE = ('서브 에이스', '서비스 위너', '더블폴트'); RALLY = ('위너', '아웃', '네트 실수')


def grp(r):
    if r['session_id'] != 'zverev_alcaraz_match_01': return 'train44' if r['clip_id'] not in EXCL else 'excluded'
    return 'ZA_S1' if r['set_id'] == 'set_01' else 'ZA_S2'


def main():
    rows = [json.loads(l) for l in VIEW.read_text().splitlines() if l.strip()]
    flags = defaultdict(list); table = defaultdict(Counter); dur = defaultdict(list)
    for r in rows:
        f = r['finish_type']; se = f in SERVE; sc = r.get('shot_count'); rsc = r.get('rally_shot_count'); g = grp(r)
        table[g][('서브 종료' if se else '랠리 종료', f)] += 1; dur[f].append(round((r['window'][1] - r['window'][0]) / r['source_fps'], 2))
        exp_sc = {'서브 에이스': 1, '서비스 위너': 2, '더블폴트': 0}.get(f)
        if se and sc is not None and sc != exp_sc: flags['serve_end_shot_count_mismatch'].append((r['clip_id'], f, sc))
        if se and rsc != {'서브 에이스': 0, '서비스 위너': 1, '더블폴트': 0}[f]: flags['serve_end_rally_shot_count_mismatch'].append((r['clip_id'], f, rsc))
        if not se and sc is not None and sc < 2: flags['rally_end_shot_count_lt2'].append((r['clip_id'], f, sc))
        if not se and sc == 2 and f != '위너': flags['rally_end_2shots_not_winner(=서비스 위너 정의와 충돌)'].append((r['clip_id'], f))
        if not se and sc == 2 and f == '위너': flags['return_winner_2shots(정의상 위너, 경계 사례)'].append(r['clip_id'])
        if f == '더블폴트' and r.get('serve_attempts') != 2: flags['double_fault_attempts_ne2'].append((r['clip_id'], r.get('serve_attempts')))
        if f in ('서브 에이스', '서비스 위너') and r['point_winner'] != r['server_position']: flags['ace_sw_winner_not_server'].append(r['clip_id'])
        if f == '더블폴트' and r['point_winner'] == r['server_position']: flags['df_winner_is_server'].append(r['clip_id'])
        if sc is None: flags['shot_count_missing'].append((r['clip_id'], f))
        seq = r.get('shot_sequence') or []
        last = seq[-1] if seq else {}
        txt = ' '.join(str(v) for v in last.values())
        if f == '서브 에이스' and len(seq) > 1 and any('리턴' in str(s.get('shot', '')) for s in seq): flags['ace_with_return_in_sequence'].append(r['clip_id'])
        if not r.get('shot_count_trainable', True): flags['shot_count_not_trainable'].append(r['clip_id'])
    res = {'view_sha256': hashlib.sha256(VIEW.read_bytes()).hexdigest(), 'n_rows': len(rows),
           'definition': '서브 종료 = 서브 에이스·서비스 위너·더블폴트 (서비스 위너 = 서브 + 리턴 접촉 후 랠리 미지속, 리턴 위너는 랠리 종료의 위너)',
           'by_group': {g: {f'{k[0]}/{k[1]}': v for k, v in sorted(c.items())} | {'서브 종료 합': sum(v for k, v in c.items() if k[0] == '서브 종료'), 'n': sum(c.values())} for g, c in table.items()},
           'flags': {k: v for k, v in flags.items()}, 'flag_counts': {k: len(v) for k, v in flags.items()},
           'duration_by_finish': {f: {'n': len(v), 'min': min(v), 'median': sorted(v)[len(v) // 2], 'max': max(v)} for f, v in dur.items()}}
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results/label_audit.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res[k] for k in ('by_group', 'flag_counts')}, ensure_ascii=False, indent=1))
    for k in ('rally_end_2shots_not_winner(=서비스 위너 정의와 충돌)', 'serve_end_shot_count_mismatch', 'serve_end_rally_shot_count_mismatch', 'ace_sw_winner_not_server', 'df_winner_is_server', 'shot_count_missing', 'return_winner_2shots(정의상 위너, 경계 사례)', 'shot_count_not_trainable'):
        if flags.get(k): print(k, flags[k])


if __name__ == '__main__':
    main()
