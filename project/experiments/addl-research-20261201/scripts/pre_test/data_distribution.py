"""학습 세트 A/B/C/D(+ val-B) 정답 클래스·영상 길이·타구 수 분포(CPU, 읽기 전용). test-B 는 라벨 봉인 → 제외.
출력: results/pre_test/DATA_DISTRIBUTION.md, data_distribution.json"""
import json, statistics as st
from collections import Counter
from pathlib import Path
A = Path(__file__).resolve().parents[2]; X = A.parent; R1 = X / 'tennisvl-qlora-20261128/data'; OUT = A / 'results/pre_test'
rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
SETS = {'A': (R1 / 'train.jsonl', R1 / 'frame_manifest.json'), 'B': (A / 'B/data/train.jsonl', A / 'B/data/frame_manifest.json'),
        'C': (A / 'C/data/train.jsonl', A / 'C/data/frame_manifest.json'), 'D': (A / 'D/data/train.jsonl', A / 'D/data/frame_manifest.json'),
        'val-B': (A / 'protocol/val_B.jsonl', A / 'valB/data/frame_manifest.json')}
pct = lambda c, n: {k: [v, round(100 * v / n, 1)] for k, v in sorted(c.items(), key=lambda x: -x[1])}
res = {}
for k, (tp, mp) in SETS.items():
    rows = rd(tp); man = json.loads(Path(mp).read_text())['clips']; n = len(rows); t = [r['target'] for r in rows]
    dur = [man[r['clip_id']]['source_frames'] / man[r['clip_id']]['source_fps'] for r in rows if r['clip_id'] in man and man[r['clip_id']].get('source_fps')]
    sc = [x['shot_count'] for x in t]
    res[k] = {'n': n, 'matches': len({r['match_id'] for r in rows}),
              'winner_role': pct(Counter('서버 득점' if x['point_winner'] == x['server'] else '리시버 득점' for x in t), n),
              'last_shot': pct(Counter(x['last_shot'] for x in t), n), 'end_phase': pct(Counter(x['end_phase'] for x in t), n),
              'server_pos': pct(Counter(x['server'] for x in t), n), 'winner_pos': pct(Counter(x['point_winner'] for x in t), n),
              'shot_bins': pct(Counter('1–2' if s <= 2 else '3–4' if s <= 4 else '5–8' if s <= 8 else '9+' for s in sc), n),
              'shot_count': {'mean': round(st.mean(sc), 2), 'median': st.median(sc), 'max': max(sc)},
              'frames': pct(Counter(len(man[r['clip_id']]['frames']) for r in rows if r['clip_id'] in man), n),
              'duration_s': {'n': len(dur), 'mean': round(st.mean(dur), 2), 'median': round(st.median(dur), 2), 'p10': round(sorted(dur)[len(dur) // 10], 2),
                             'p90': round(sorted(dur)[len(dur) * 9 // 10], 2), 'max': round(max(dur), 2),
                             'bins': pct(Counter('<6' if d < 6 else '6–10' if d < 10 else '10–15' if d < 15 else '≥15' for d in dur), len(dur))} if dur else None}
(OUT / 'data_distribution.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
f = lambda d: ' · '.join(f'{k} {v[0]} ({v[1]}%)' for k, v in d.items())
L = ['# 학습 데이터 분포 (A ⊂ B ⊂ C ⊂ D, val-B 참고; test-B 봉인으로 제외)', '']
for key, lab in [('winner_role', '득점자 역할'), ('last_shot', '마지막 타구'), ('end_phase', '종료 국면'), ('server_pos', '서버 위치'), ('winner_pos', '득점자 위치'),
                 ('shot_bins', '타구 수 구간'), ('frames', '입력 프레임 수')]:
    L += [f'## {lab}', '', '| 세트 | 분포 |', '|---|---|'] + [f"| {k} (n={v['n']}) | {f(v[key])} |" for k, v in res.items()] + ['']
L += ['## 타구 수·영상 길이', '', '| 세트 | 타구 수 평균/중앙/최대 | 길이 평균/중앙 s | p10–p90 s | 최대 s | 길이 구간 |', '|---|---|---|---|---|---|']
L += [f"| {k} | {v['shot_count']['mean']}/{v['shot_count']['median']}/{v['shot_count']['max']} | {v['duration_s']['mean']}/{v['duration_s']['median']} | {v['duration_s']['p10']}–{v['duration_s']['p90']} | {v['duration_s']['max']} | {f(v['duration_s']['bins'])} |" for k, v in res.items()]
(OUT / 'DATA_DISTRIBUTION.md').write_text('\n'.join(L) + '\n'); print('\n'.join(L))
