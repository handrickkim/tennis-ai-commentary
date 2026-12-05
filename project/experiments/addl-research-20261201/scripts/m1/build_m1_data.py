"""M1 학습 데이터 생성(CPU). A 학습 3,113(r1 data/train.jsonl) → J 3,113 + C 3,113 = 6,226행. 있으면 거부.
- J 행: 원본 행 그대로(정답 = 5항목 JSON, PROMPT5).
- C 행: 같은 클립, target 에 '_c'(Tier1 한국어 해설, multitask_1203/scripts/mt_prep.py compose(target, seed=i), tier2=False)와 '_task'='C' 추가.
  해설의 모든 진술은 정답 5항목과 그 결정적 유도(서브 득점·더블폴트·리턴 실수/위너·랠리 길이 구간·위너/실수)뿐이다. 새 정보 없음.
- 나머지(split, val, test, frame_manifest)는 r1 data 심볼릭 링크. M1/valB 는 valB data 링크 + runs 링크."""
import json, random, os
from pathlib import Path
A = Path(__file__).resolve().parents[2]; X = A.parent; R1D = X / 'tennisvl-qlora-20261128/data'; M = A / 'M1'
if (M / 'data/train.jsonl').exists(): raise SystemExit('M1/data/train.jsonl 이미 있음 — 덮어쓰지 않음')
src = (A / 'multitask_1203/scripts/mt_prep.py').read_text(); ns = {'random': random}; exec(src[src.index('def compose'):src.index('lens = [')], ns); compose = ns['compose']
(M / 'data').mkdir(parents=True, exist_ok=True)
for f in ('frame_manifest.json', 'split.json', 'test.jsonl', 'val.jsonl'): os.symlink(R1D / f, M / 'data' / f)
rows = [json.loads(l) for l in open(R1D / 'train.jsonl') if l.strip()]
out = []
for i, r in enumerate(rows):
    out.append(r)
    c = dict(r); c['target'] = {**r['target'], '_task': 'C', '_c': compose(r['target'], seed=i)[0]}; out.append(c)
(M / 'data/train.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out))
(M / 'valB/data').mkdir(parents=True, exist_ok=True); (M / 'valB/runs').mkdir(exist_ok=True); (M / 'runs').mkdir(exist_ok=True); (M / 'results').mkdir(exist_ok=True)
for f in ('frame_manifest.json', 'val.jsonl'): os.symlink(Path('../../../valB/data') / f, M / 'valB/data' / f)
os.symlink(Path('../../runs/M1_s42'), M / 'valB/runs/M1_s42')
print('rows', len(out), 'J', sum('_c' not in r['target'] for r in out), 'C', sum('_c' in r['target'] for r in out))
