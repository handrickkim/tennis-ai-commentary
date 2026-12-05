"""G0 영상 의존성 시험 — 준비만(CPU). GPU 실행은 별도 승인(logs/g0_run_prepared.sh).
목적: 기존 모델이 득점자·마지막 타구를 예측할 때 영상 내용에 얼마나 반응하는지 본다. 영상 이해 능력을 판정하는 시험이 아니다.

사전 고정(이 스크립트 실행 시점, 결과 보기 전):
- 모델: A_s42_e2(r1/epoch2), B_s42_e2(B_s42/epoch2, 현재 잠정 선정), D_s42_e1(D_s42/epoch1). 프롬프트 PROMPT5, greedy 64 토큰 = evaluate.py 그대로.
- 대상: val-B 680 중 경기(17)마다 12클립 = 204 (경기별 clip_id 정렬 후 random.Random(20261202).sample). test-B 미사용.
- 조건: normal(저장된 val-B 예측 재사용, 첫 20클립은 재현 확인용으로 다시 추론), black(같은 장 수·크기·시각 메타데이터의 검은 프레임),
  swap(다른 포인트 영상: 아래 규칙의 donor 클립 manifest 를 그대로 사용, 정답·clip_id 는 원래 클립).
- swap 규칙: donor ∈ val-B 680, (1) 다른 경기, (2) 같은 프레임 수 N, (3) 정답 득점자 위치가 다름, (4) 정답 마지막 타구가 다름 → 같은 정답 영상으로 바뀌는 경우 없음.
  후보 중 random.Random(20261203) 순서로, 이미 쓴 donor 는 가능한 한 다시 쓰지 않음(부족하면 재사용 허용, 기록).
- 한계: 검은 화면은 학습 분포 밖 입력이다. 예측 변화율만으로 영상 이해 여부를 단정하지 않는다.
출력: g0/selection.json, g0/{normal,black,swap}/data/{val.jsonl,frame_manifest.json}, g0/{cond}/runs/* (기존 어댑터 링크), g0/black_png/, g0/FREEZE_g0.sha256"""
import hashlib, json, random, struct, sys, zlib
from collections import defaultdict
from pathlib import Path
A = Path(__file__).resolve().parents[1]; G0 = A / 'g0'
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
sha = lambda b: hashlib.sha256(b).hexdigest()
if (G0 / 'selection.json').exists(): raise SystemExit('g0/selection.json 이미 있음 — 사전 고정 보존(덮어쓰지 않음)')
rows = rd(A / 'valB/data/val.jsonl'); man = json.loads((A / 'valB/data/frame_manifest.json').read_text())['clips']
assert len(rows) == 680 and all(r['clip_id'] in man for r in rows)
by = defaultdict(list)
for r in rows: by[r['match_id']].append(r)
rng = random.Random(20261202); sub = []
for m in sorted(by): sub += rng.sample(sorted(by[m], key=lambda r: r['clip_id']), 12)
N = lambda c: len(man[c]['frames'])
order = list(range(len(sub))); random.Random(20261203).shuffle(order); used = set(); donor = {}; reuse = 0
for j in order:
    t = sub[j]; tg = t['target']
    cand = sorted([r for r in rows if r['match_id'] != t['match_id'] and N(r['clip_id']) == N(t['clip_id']) and r['target']['point_winner'] != tg['point_winner']
                   and r['target']['last_shot'] != tg['last_shot']], key=lambda r: r['clip_id'])
    if not cand: raise SystemExit(f'donor 없음 {t["clip_id"]}')
    free = [r for r in cand if r['clip_id'] not in used]; pick = random.Random(f"{20261203}-{t['clip_id']}").choice(free or cand); reuse += not free
    used.add(pick['clip_id']); donor[t['clip_id']] = pick['clip_id']


def png_black(w, h):   # 8-bit RGB 검은 PNG(표준 라이브러리만)
    raw = b''.join(b'\x00' + b'\x00' * (3 * w) for _ in range(h))
    ch = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    return b'\x89PNG\r\n\x1a\n' + ch(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + ch(b'IDAT', zlib.compress(raw, 9)) + ch(b'IEND', b'')


def size(p):
    b = Path(p).read_bytes()[:24]; return struct.unpack('>II', b[16:24])


(G0 / 'black_png').mkdir(parents=True, exist_ok=True); blk = {}
mf = {'normal': {}, 'black': {}, 'swap': {}}
for t in sub:
    c = t['clip_id']; e = man[c]
    mf['normal'][c] = e; mf['swap'][c] = man[donor[c]]
    fr = []
    for f in e['frames']:
        w, h = size(f['file'])
        if (w, h) not in blk:
            p = G0 / 'black_png' / f'black_{w}x{h}.png'; data = png_black(w, h); p.write_bytes(data)
            blk[(w, h)] = {'file': str(p), 'png_sha256': sha(data), 'rgb_sha256': sha(b'\x00' * (w * h * 3))}
        fr.append({**f, **blk[(w, h)]})
    mf['black'][c] = {**e, 'frames': fr}
REPRO = sorted(t['clip_id'] for t in sub)[:20]
runs = {'r1': A / 'valB/runs/r1', 'B_s42': A / 'valB/runs/B_s42', 'D_s42': A / 'valB/runs/D_s42'}
for cond in mf:
    d = G0 / cond; (d / 'data').mkdir(parents=True, exist_ok=True); (d / 'runs').mkdir(exist_ok=True)
    keep = REPRO if cond == 'normal' else [t['clip_id'] for t in sub]
    (d / 'data/val.jsonl').write_text(''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in sub if t['clip_id'] in set(keep)))
    (d / 'data/frame_manifest.json').write_text(json.dumps({'g0_condition': cond, 'clips': {c: mf[cond][c] for c in keep}}, ensure_ascii=False))
    for k, v in runs.items(): (d / 'runs' / k).symlink_to(v.resolve())
sel = {'fixed_at': __import__('time').strftime('%Y-%m-%d %H:%M:%S'), 'systems': ['r1/epoch2', 'B_s42/epoch2', 'D_s42/epoch1'], 'labels': {'r1/epoch2': 'A_s42_e2', 'B_s42/epoch2': 'B_s42_e2', 'D_s42/epoch1': 'D_s42_e1'},
       'n_subset': len(sub), 'per_match': 12, 'subset': [t['clip_id'] for t in sub], 'donor': donor, 'donor_reused': reuse, 'normal_repro_ids': REPRO,
       'frame_count_dist': {n: sum(N(t['clip_id']) == n for t in sub) for n in (8, 12, 16)}, 'black_png': {f'{w}x{h}': v for (w, h), v in blk.items()},
       'swap_checks': {'same_match': sum(next(r for r in rows if r['clip_id'] == donor[t['clip_id']])['match_id'] == t['match_id'] for t in sub),
                       'same_winner_pos': sum(next(r for r in rows if r['clip_id'] == donor[t['clip_id']])['target']['point_winner'] == t['target']['point_winner'] for t in sub),
                       'same_last_shot': sum(next(r for r in rows if r['clip_id'] == donor[t['clip_id']])['target']['last_shot'] == t['target']['last_shot'] for t in sub),
                       'same_N': sum(N(donor[t['clip_id']]) == N(t['clip_id']) for t in sub), 'self_donor': sum(donor[t['clip_id']] == t['clip_id'] for t in sub)}}
(G0 / 'selection.json').write_text(json.dumps(sel, ensure_ascii=False, indent=1))
fz = [G0 / 'selection.json', Path(__file__)] + [G0 / c / 'data' / f for c in mf for f in ('val.jsonl', 'frame_manifest.json')]
(G0 / 'FREEZE_g0.sha256').write_text(''.join(f'{sha(p.read_bytes())}  {p.relative_to(A)}\n' for p in fz))
print(json.dumps({k: sel[k] for k in ('n_subset', 'donor_reused', 'frame_count_dist', 'swap_checks', 'black_png')}, ensure_ascii=False, indent=1))
