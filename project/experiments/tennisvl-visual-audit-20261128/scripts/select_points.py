"""Visual Evidence Audit 30포인트 선정(고정, seed 42). CPU, 읽기 전용.
모집단: r1 학습 3,113 클립(로컬 영상 있음) 중
  - 제외: 분해 검토 24사례, S2 정제 목록 전체(수정 9·제외 116·유지 확인 13 포함 = refine CSV 의 모든 ID), 이전 오류 검토 24포인트
  - 라벨 신뢰 조건: 랠리 규칙(A) = 점수 전이(C) 로 결정된 클립만(주석 오류가 아니라 '시각 정보'를 보기 위함)
층화(원본 라벨 기준): 1–2구 서버6·리시버6 / 3–4구 서버3·리시버3 / 5구+ 서버6·리시버6 = 30. 경기당 1개, 칸 안 대회 중복 최소화.
검증 340·공식 테스트 380·AF 122 미사용. 출력: results/selection.json"""
import csv, hashlib, json, random
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; R1 = EXP / 'tennisvl-qlora-20261128'
DEC = EXP / 'tennisvl-decomposed-20261128'; H24 = EXP / 'tennisvl-decomposed-h24-20261128'; ER = EXP / 'tennisvl-error-review-20261128'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows = [json.loads(l) for l in open(R1 / 'data/train.jsonl')]
O = {json.loads(l)['clip_id']: json.loads(l) for l in open(DEC / 'results/intermediate_train.jsonl')}
ex24 = {c['clip_id'] for c in json.loads((DEC / 'review/cases.json').read_text())}
exs2 = {r['clip_id'] for r in csv.DictReader(open(H24 / 'results/refine_candidates_r1train.csv', encoding='utf-8-sig'))}
exer = {p['clip_id'] for p in json.loads((ER / 'review/points.json').read_text())['points']}
EXCL = ex24 | exs2 | exer
val = {json.loads(l)['clip_id'] for l in open(R1 / 'data/val.jsonl')}; test = {json.loads(l)['clip_id'] for l in open(R1 / 'data/test.jsonl')}
pool = [r for r in rows if r['clip_id'] not in EXCL and O[r['clip_id']]['C_score'] and O[r['clip_id']]['A_rule'] == O[r['clip_id']]['C_score']
        and (R1 / 'data/clips' / f"{r['clip_id']}.mp4").exists()]
L = lambda n: '1-2' if n <= 2 else '3-4' if n <= 4 else '5+'
W = lambda t: 'server' if t['point_winner'] == t['server'] else 'returner'
PLAN = [('1-2', 'server', 6), ('1-2', 'returner', 6), ('3-4', 'server', 3), ('3-4', 'returner', 3), ('5+', 'server', 6), ('5+', 'returner', 6)]
rng = random.Random(42); used = set(); picked = []
for lb, wr, k in PLAN:
    cand = [r for r in pool if L(r['target']['shot_count']) == lb and W(r['target']) == wr]; rng.shuffle(cand); tours = Counter(); got = []
    for strict in (True, False):
        for r in cand:
            if len(got) == k: break
            t = r['match_id'].split('-')[2]
            if r['match_id'] in used or r in got or (strict and tours[t] >= -(-k // 4)): continue
            got.append(r); used.add(r['match_id']); tours[t] += 1
    assert len(got) == k, (lb, wr, len(got)); picked += [(lb, wr, r) for r in got]
order = list(range(len(picked))); rng.shuffle(order)   # 검토 순서는 칸과 무관하게 섞음(블라인드)
pts = [{'no': i + 1, 'clip_id': picked[j][2]['clip_id'], 'match_id': picked[j][2]['match_id'], 'length_bucket': picked[j][0], 'label_winner_role': picked[j][1]}
       for i, j in enumerate(order)]
assert not ({p['clip_id'] for p in pts} & (EXCL | val | test))
out = {'criteria': __doc__, 'seed': 42, 'pool_size': len(pool), 'excluded_ids': {'decomposed24': len(ex24), 's2_refine_list': len(exs2), 'error_review24': len(exer)},
       'distribution': {'length×winner': dict(Counter(f"{p['length_bucket']}|{p['label_winner_role']}" for p in pts)),
                        'tournament': dict(Counter(p['match_id'].split('-')[2] for p in pts)), 'gender': dict(Counter(p['match_id'].split('-')[1] for p in pts)), 'matches': len({p['match_id'] for p in pts})},
       'inputs_sha256': {'r1_train': sha(R1 / 'data/train.jsonl'), 'intermediate': sha(DEC / 'results/intermediate_train.jsonl'), 'refine_csv': sha(H24 / 'results/refine_candidates_r1train.csv')},
       'points': pts}
dst = ROOT / 'results/selection.json'
if dst.exists(): raise FileExistsError('선정 고정됨 — 덮어쓰지 않음')
dst.write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps({k: v for k, v in out.items() if k not in ('points', 'criteria')}, ensure_ascii=False, indent=1))
