"""규모 실험 데이터 목록 준비(CPU, 다운로드 없음). 고정된 중첩 목록(scale-extval-plan-20261201/results/train_ids_S*.txt, 해시 고정)을 그대로 쓴다.
- B(6,442): 기존 B/data/train.jsonl 을 그대로 둔다(변경 없음). S6k 목록과 같은지만 확인.
- C(9,539)·D(21,236): C/data/train.jsonl, D/data/train.jsonl 생성. 행 형식·값은 B와 같은 방식(labels.target, 라벨 변경 없음).
  r1 3,113 행은 r1 train.jsonl 과 byte 단위로 같은 target 인지 확인.
- valB: 평가 전용 루트(valB/data/val.jsonl → protocol/val_B.jsonl 심볼릭 링크, runs/ 에 각 실험 run 링크는 평가 직전에 만든다).
- 각 실험 폴더의 val/test/split 은 r1 파일 심볼릭 링크(train.py 의 분리 검사용).
- 다운로드 목록: pool(공유 저장소)에 받을 클립 = (B ∪ C ∪ D ∪ val-B ∪ test-B) − r1 로컬 3,853. 승인 후 fetch_pool.py 가 사용.
"""
import collections as C, hashlib, json, os, sys
from pathlib import Path
X = Path(__file__).resolve().parents[2]; A = X / 'addl-research-20261201'; QL = X / 'tennisvl-qlora-20261128'; INT = X / 'tennisvl-integration-20261127'
PLAN = X / 'scale-extval-plan-20261201/results'
sys.dont_write_bytecode = True; sys.path.insert(0, str(QL / 'scripts')); import labels as L  # noqa: E402
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
fz = dict(reversed(l.split()) for l in (PLAN / 'FREEZE_scale_ids.sha256').read_text().splitlines())
for k in ('S6k', 'S9k', 'S21k'):
    assert sha(PLAN / f'train_ids_{k}.txt') == fz[f'results/train_ids_{k}.txt'], f'{k} 목록 해시 불일치'
ids = {k: (PLAN / f'train_ids_{k}.txt').read_text().split() for k in ('S3k', 'S6k', 'S9k', 'S21k')}
r1 = {r['clip_id']: r for r in rd(QL / 'data/train.jsonl')}; Brows = {r['clip_id']: r for r in rd(A / 'B/data/train.jsonl')}
assert set(Brows) == set(ids['S6k']), 'B 학습 목록이 S6k 와 다름'
assert all(Brows[c]['target'] == r1[c]['target'] for c in r1), 'B 안의 r1 라벨이 바뀜'
split = json.load(open(QL / 'data/split.json')); trainM = set(split['train_matches'])
pool = {}
for r in rd(INT / 'meta/rallies_train.jsonl'):
    if r['match_id'] not in trainM: continue
    t, _ = L.target(r['meta'])
    if t:
        ss = r['meta']['score_state']; cid = Path(r['video']).stem
        pool[cid] = {'clip_id': cid, 'video': r['video'], 'match_id': r['match_id'], 'target': t, 'server_name': ss['server'], 'returner_name': ss['returner'],
                     'winner_name': ss['server'] if t['point_winner'] == t['server'] else ss['returner'], 'commentary_en': r['commentary_en']}
for c, r in Brows.items():   # B 행 생성 방식과 같은지(필드·값) 확인
    assert {k: r[k] for k in pool[c]} == pool[c], f'행 형식 차이 {c}'
out = {}
for exp, key in (('C', 'S9k'), ('D', 'S21k')):
    d = A / exp / 'data'; d.mkdir(parents=True, exist_ok=True); (A / exp / 'logs').mkdir(exist_ok=True); (A / exp / 'results').mkdir(exist_ok=True)
    rows = [Brows.get(c) or pool[c] for c in sorted(ids[key])]
    p = d / 'train.jsonl'
    if p.exists():
        assert p.read_text() == ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), f'{p} 가 이미 있고 내용이 다름(덮어쓰지 않음)'
    else:
        p.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    for f in ('val.jsonl', 'test.jsonl', 'split.json'):
        if not (d / f).exists(): os.symlink(QL / 'data' / f, d / f)
    t = [r['target'] for r in rows]
    out[exp] = {'n': len(rows), 'sha256': sha(p), 'server_win_rate': round(sum(x['point_winner'] == x['server'] for x in t) / len(t), 4),
                'backhand_share': round(sum(x['last_shot'] == '백핸드' for x in t) / len(t), 4), 'contains_B': set(Brows) <= {r['clip_id'] for r in rows}}
vb = A / 'valB/data'; vb.mkdir(parents=True, exist_ok=True); (A / 'valB/runs').mkdir(exist_ok=True); (A / 'valB/results').mkdir(exist_ok=True)
if not (vb / 'val.jsonl').exists(): os.symlink(A / 'protocol/val_B.jsonl', vb / 'val.jsonl')
local = {p.stem for p in (QL / 'data/clips').rglob('*.mp4')}
zi = {Path(e['name']).stem: e for e in json.load(open(INT / 'meta/clips_zip_index.json'))['entries'] if e['name'].endswith('.mp4')}
need = {'S6k': set(ids['S6k']) - local, 'S9k': set(ids['S9k']) - local, 'S21k': set(ids['S21k']) - local,
        'valB': {r['clip_id'] for r in rd(A / 'protocol/val_B_ids.jsonl')} - local, 'testB': {r['clip_id'] for r in rd(A / 'protocol/test_B_ids.jsonl')} - local}
plan = A / 'pool/plan'; plan.mkdir(parents=True, exist_ok=True)
for k, v in need.items():
    (plan / f'download_{k}.txt').write_text(''.join(zi[c]['name'] + '\n' for c in sorted(v)))
union = set().union(*need.values())
gb = lambda s: round(sum(zi[c]['csize'] for c in s) / 1e9, 2)
summary = {'experiments': out, 'B_unchanged_sha256': sha(A / 'B/data/train.jsonl'), 'download_GB': {k: [len(v), gb(v)] for k, v in need.items()},
           'download_union': [len(union), gb(union)], 'download_valB_testB_S6k': [len(need['valB'] | need['testB'] | need['S6k']), gb(need['valB'] | need['testB'] | need['S6k'])],
           'nested_ok': set(ids['S3k']) <= set(ids['S6k']) <= set(ids['S9k']) <= set(ids['S21k'])}
(A / 'pool/plan/scale_data_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
(A / 'FREEZE_scale_data.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(A)}\n' for p in [A / 'C/data/train.jsonl', A / 'D/data/train.jsonl', A / 'B/data/train.jsonl', *sorted(plan.glob('download_*.txt'))]))
print(json.dumps(summary, ensure_ascii=False, indent=1))
