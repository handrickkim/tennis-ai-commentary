"""Train·Validation·Test 중복·누수 검사(CPU, 읽기 전용). test-B 는 ID 파일(protocol/test_B_ids.jsonl)만 읽고 라벨(sealed/)은 열지 않는다.
검사: (1) 클립 ID 중복 (2) 경기 ID 중복 (3) 같은 경기 안 프레임 구간 겹침(근접 중복 영상) (4) 같은 날짜·같은 선수 조합의 다른 경기 ID(같은 경기 이중 등록)
      (5) 학습 세트 내부 중복 (6) 프레임 파일 경로 공유 (7) test-B 영상·프레임 준비 상태(ID 기준).
출력: results/pre_test/leak_check.json, LEAK_CHECK.md"""
import json, re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
A = Path(__file__).resolve().parents[2]; X = A.parent; R1 = X / 'tennisvl-qlora-20261128/data'
OUT = A / 'results/pre_test'; OUT.mkdir(parents=True, exist_ok=True)
rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
SETS = {'train_A(r1)': R1 / 'train.jsonl', 'train_B': A / 'B/data/train.jsonl', 'train_C': A / 'C/data/train.jsonl', 'train_D': A / 'D/data/train.jsonl',
        'val340': R1 / 'val.jsonl', 'valB': A / 'protocol/val_B_ids.jsonl', 'test400': R1 / 'test.jsonl', 'test380': X / 'official-test-r1-epoch2-20261129/data/test.jsonl',
        'testB': A / 'protocol/test_B_ids.jsonl'}
TRAIN = [k for k in SETS if k.startswith('train')]; EVAL = [k for k in SETS if not k.startswith('train')]
ID = re.compile(r'^(.*)_(\d+)_(\d+)$')


def parse(cid):
    m = ID.match(cid); return (m.group(1), int(m.group(2)), int(m.group(3))) if m else (cid, None, None)


def players_key(mid):   # 20190126-W-Australian_Open-F-Naomi_Osaka-Petra_Kvitova → (연도, 성별, 선수 조합)
    p = mid.split('-')
    return (p[0][:4], p[1], frozenset(p[4:])) if len(p) >= 6 else None


def main():
    S = {k: rd(v) for k, v in SETS.items()}   # testB: ID 파일(라벨 없음)
    ids = {k: [r['clip_id'] for r in v] for k, v in S.items()}; mids = {k: {r['match_id'] for r in v} for k, v in S.items()}
    res = {'sizes': {k: {'clips': len(v), 'unique': len(set(v)), 'matches': len(mids[k])} for k, v in ids.items()}}
    # 학습 세트 포함 관계(설계상 A ⊂ B ⊂ C ⊂ D 여부 — 확인만)
    res['train_nesting'] = {f'{a}⊂{b}': set(ids[a]) <= set(ids[b]) for a, b in [('train_A(r1)', 'train_B'), ('train_B', 'train_C'), ('train_C', 'train_D')]}
    pair = {}
    for a, b in combinations(SETS, 2):
        if a in TRAIN and b in TRAIN: continue
        pair[f'{a}|{b}'] = {'clip_overlap': len(set(ids[a]) & set(ids[b])), 'match_overlap': len(mids[a] & mids[b])}
    res['pairs'] = pair
    # 프레임 구간 겹침: 같은 경기에서 서로 다른 세트의 클립 구간이 겹치는가(같은 장면의 근접 중복)
    iv = defaultdict(list)
    for k, v in ids.items():
        for c in set(v):
            m, s, e = parse(c)
            if s is not None: iv[m].append((s, e, k, c))
    ov = defaultdict(int); ex = defaultdict(list)
    for m, L in iv.items():
        L.sort()
        for i in range(len(L)):
            for j in range(i + 1, len(L)):
                if L[j][0] > L[i][1]: break
                a, b = L[i][2], L[j][2]
                if a == b or L[i][3] == L[j][3] or (a in TRAIN and b in TRAIN): continue
                key = '|'.join(sorted([a, b])); ov[key] += 1
                if len(ex[key]) < 3: ex[key].append([L[i][3], L[j][3]])
    res['interval_overlap_cross_set'] = {k: {'n': v, 'examples': ex[k]} for k, v in sorted(ov.items())}
    # 같은 날짜·선수 조합인데 경기 ID 가 다른 경우(이중 등록 의심)
    pk = defaultdict(set)
    for k in SETS:
        for m in mids[k]: pk[players_key(m)].add(m)
    res['same_players_year_diff_match_id'] = [sorted(v) for kk, v in pk.items() if kk and len(v) > 1]
    tr_m = set().union(*(mids[k] for k in TRAIN))
    res['train_vs_eval_same_players_year'] = sorted({m for v in res['same_players_year_diff_match_id'] for m in v if any(x in tr_m for x in v) and m not in tr_m})
    # 세트 내부 중복
    res['within_set_duplicates'] = {k: len(v) - len(set(v)) for k, v in ids.items()}
    # 프레임 내용 중복: manifest 의 png_sha256(없으면 파일 경로)으로 세트 간 같은 이미지가 있는지(재인코딩 없는 완전 중복만 탐지)
    mans = [A / 'pool/data/frame_manifest.json', A / 'valB/data/frame_manifest.json', R1 / 'frame_manifest.json']
    owner = {}
    for c in ids: 
        for x in ids[c]: owner.setdefault(x, set()).add(c)
    seen = defaultdict(set); nfr = 0
    for p in mans:
        for cid, v in json.loads(p.read_text())['clips'].items():
            for f in v['frames']:
                h = f.get('png_sha256') or f.get('file') if isinstance(f, dict) else f; nfr += 1
                seen[h].add(cid)
    dup = defaultdict(int); dex = defaultdict(list)
    for h, cs in seen.items():
        if len(cs) < 2: continue
        sets = set().union(*(owner.get(c, {'(미사용)'}) for c in cs))
        if len(sets) < 2 and len(cs) < 2: continue
        for c1, c2 in combinations(sorted(cs), 2):
            s1, s2 = owner.get(c1, {'(미사용)'}), owner.get(c2, {'(미사용)'})
            for a1 in s1:
                for b1 in s2:
                    if a1 == b1 or (a1 in TRAIN and b1 in TRAIN): continue
                    k = '|'.join(sorted([a1, b1])); dup[k] += 1
                    if len(dex[k]) < 3: dex[k].append([c1, c2])
    res['frame_content_dup_cross_set'] = {'frames_hashed': nfr, 'pairs': {k: {'n_frame_pairs': v, 'examples': dex[k]} for k, v in dup.items()}}
    # test-B 준비 상태(ID 기준만, 라벨 미열람)
    pman = json.loads((A / 'pool/data/frame_manifest.json').read_text())['clips']
    tb = ids['testB']; clips = A / 'pool/data/clips'
    res['testB_ready'] = {'ids': len(tb), 'video_present': sum((clips / f'{c}.mp4').exists() for c in tb) if clips.exists() else 0,
                          'frames_in_pool_manifest': sum(c in pman for c in tb), 'labels_file_opened': False}
    # 요약 판정
    bad = {k: v for k, v in pair.items() if (k.split('|')[0] in TRAIN or k.split('|')[1] in TRAIN) and (v['clip_overlap'] or v['match_overlap'])}
    cross_eval_bad = {k: v for k, v in pair.items() if k.split('|')[0] in EVAL and k.split('|')[1] in EVAL and v['clip_overlap']
                      and k not in ('test400|test380',)}
    res['verdict'] = {'train_eval_overlap': bad, 'eval_eval_clip_overlap(test380⊂test400 제외)': cross_eval_bad,
                      'interval_overlap_involving_train': {k: v for k, v in res['interval_overlap_cross_set'].items() if any(t in k for t in TRAIN)},
                      'frame_dup_involving_train': {k: v for k, v in dup.items() if any(t in k for t in TRAIN)},
                      'ok': not bad and not cross_eval_bad and not any(any(t in k for t in TRAIN) for k in ov) and not any(any(t in k for t in TRAIN) for k in dup)}
    (OUT / 'leak_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    L = ['# 데이터 중복·누수 검사 (ID·경기·구간 기준, test-B 라벨 미열람)', '', '| 세트 | 클립 | 고유 | 경기 |', '|---|---|---|---|']
    L += [f"| {k} | {v['clips']} | {v['unique']} | {v['matches']} |" for k, v in res['sizes'].items()]
    L += ['', f"학습 세트 포함 관계: {res['train_nesting']}", '', '| 쌍 | 클립 겹침 | 경기 겹침 |', '|---|---|---|']
    L += [f"| {k} | {v['clip_overlap']} | {v['match_overlap']} |" for k, v in pair.items()]
    L += ['', '같은 경기 안 프레임 구간 겹침(다른 세트 간): ' + json.dumps(res['interval_overlap_cross_set'], ensure_ascii=False),
          '', f"같은 연도·선수 조합의 다른 경기 ID: {len(res['same_players_year_diff_match_id'])}건; 그중 학습↔평가 걸침: {res['train_vs_eval_same_players_year']}",
          f"세트 내부 중복: {res['within_set_duplicates']}", f"프레임 내용(png SHA-256) 세트 간 중복: {json.dumps(res['frame_content_dup_cross_set'], ensure_ascii=False)}",
          f"test-B 준비(ID 기준): {res['testB_ready']}", '', f"**판정: {'누수 없음' if res['verdict']['ok'] else '확인 필요'}**"]
    (OUT / 'LEAK_CHECK.md').write_text('\n'.join(L) + '\n'); print('\n'.join(L[-8:]))


if __name__ == '__main__':
    main()
