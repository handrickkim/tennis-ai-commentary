"""CPU 전용 전처리(승인 12-05): 확정 ID·해시 재확인 → 경기 분리 재확인 → 프레임 추출(8장, 기존 xf.save = MAX_SIDE 640, 32배수 → 1280×720 원본은 640×352)
→ TC/TS 학습 JSONL, 평가 manifest(A8/C1/B8), PREREG 고정. 결과가 있으면 거부(덮어쓰지 않음).
- 프레임 시각(초): A8 = T*(i+0.5)/8, C1 = (T-2.0)+OFF, B8 = hit+OFF(타구 시각 미검증 진단용), OFF = [-0.48,-0.24,-0.08,0,0.08,0.24,0.48,0.96]
  (build_audit_and_compare.py 와 같은 정의). 프레임 번호 = round(t*fps), [0, n-1]로 자른다. T = source_frames/fps (pool manifest).
- TS: 같은 898개, 라벨만 random.Random(1205) 로 섞음(분포 동일).
usage: tennis-vlm-env/bin/python -I -B prepare_tc.py"""
import hashlib, json, random, re, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
E = Path(__file__).resolve().parents[1]; H = E.parent; A = H.parent; X = A.parent
sys.path.insert(0, str(X / 'fullmatch-zverev-alcaraz-20261123'))
S2 = H / 'audit_step2_1205'
OFF = [-0.48, -0.24, -0.08, 0.0, 0.08, 0.24, 0.48, 0.96]
CLASSES = ['서브', '그라운드', '발리', '스매시', '드롭샷', '로브']
PROMPT_TECH = '이 테니스 포인트를 끝낸 마지막 타구의 기술은 무엇인가요? 서브, 그라운드, 발리, 스매시, 드롭샷, 로브 중 하나를 JSON {"technique": "기술 이름"} 한 줄로만 답하세요.'
mid = lambda k: re.sub(r'_\d+_\d+$', '', k)
sha = lambda b: hashlib.sha256(b).hexdigest()
MAN = json.loads((A / 'pool/data/frame_manifest.json').read_text())['clips']


def times(meth, T, hit):
    if meth == 'A8': ts = [T * (i + 0.5) / 8 for i in range(8)]
    elif meth == 'C1': ts = [T - 2.0 + o for o in OFF]
    else: ts = [hit + o for o in OFF]
    return [min(max(t, 0.0), T - 1e-3) for t in ts]


def work(job):
    import cv2
    import extract_frames_var as xf
    clip, meth, hit = job
    m = MAN[clip]; fps = m['source_fps']; n = m['source_frames']; T = n / fps
    d = E / 'frames' / meth / clip; d.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(A / 'pool/data/clips' / f'{clip}.mp4'))
    idx = [min(max(int(round(t * fps)), 0), n - 1) for t in times(meth, T, hit)]
    frames = [xf.save(cap, i, d / f'f{k:02d}_{i:05d}.png', fps)[0] for k, i in enumerate(idx)]
    return clip, meth, {'frames': frames, 'source_frames': n, 'source_fps': fps, 'rule': {'method': meth, 'T': round(T, 3), 'hit': hit, 'indices': idx}}


if __name__ == '__main__':
    for p in ('frames', 'data', 'TC', 'TS', 'PREREG_TC.md'):
        if (E / p).exists(): sys.exit(f'{p} 이미 있음 — 덮어쓰지 않음')
    # ---- 1. 확정 데이터·해시·경기 분리 재확인
    st = json.loads((S2 / 'step2_summary.json').read_text()); tr = json.loads((S2 / 'train_ids.json').read_text()); ev = json.loads((S2 / 'eval_ids.json').read_text())
    h = lambda L: sha('\n'.join(sorted(e['clip'] + '\t' + e['label'] for e in L)).encode())
    assert h(tr) == st['hashes']['train_ids_sorted'] == '517944b0ed330f90d6a32375d8cc6b1c94914b95db467c3a6c660be32b799af8', '학습 ID 해시 불일치'
    assert h(ev) == st['hashes']['eval_ids_sorted'] == '692e91676a1683236a71e71ba93e1893302edc2284276f7007040fba73d453ec', '평가 ID 해시 불일치'
    sp = json.loads((H / 'experiment_split.json').read_text()); TRM, EVM = set(sp['train_matches']), set(sp['eval_matches'])
    Bsplit = json.loads((A / 'B/data/split.json').read_text()); BT = {json.loads(l)['clip_id'] for l in (A / 'B/data/train.jsonl').read_text().splitlines()}
    chk = {'n_train': len(tr), 'n_eval': len(ev), 'train_in_train_matches': all(mid(e['clip']) in TRM for e in tr), 'eval_in_eval_matches': all(mid(e['clip']) in EVM for e in ev),
           'match_overlap': len({mid(e['clip']) for e in tr} & {mid(e['clip']) for e in ev}), 'clip_overlap': len({e['clip'] for e in tr} & {e['clip'] for e in ev}),
           'eval_in_Btrain': sum(e['clip'] in BT for e in ev), 'all_in_B_train_matches(165)': all(mid(e['clip']) in set(Bsplit['train_matches']) for e in tr + ev),
           'any_val_or_test_match': sum(mid(e['clip']) in set(Bsplit['val_matches']) | set(Bsplit['test_matches']) for e in tr + ev),
           'classes_train': dict(Counter(e['label'] for e in tr)), 'classes_eval': dict(Counter(e['label'] for e in ev)), 'labels_ok': all(e['label'] in CLASSES for e in tr + ev)}
    assert chk['train_in_train_matches'] and chk['eval_in_eval_matches'] and not chk['match_overlap'] and not chk['clip_overlap'] and not chk['eval_in_Btrain'] \
        and chk['all_in_B_train_matches(165)'] and not chk['any_val_or_test_match'] and chk['labels_ok'], chk
    print('CHECK', json.dumps(chk, ensure_ascii=False), flush=True)
    # B8 용 메타 타구 시각(평가 클립만, rallies_train)
    need = {e['clip'] for e in ev}; hit = {}
    for line in open(X / 'tennisvl-integration-20261127/meta/rallies_train.jsonl'):
        r = json.loads(line); k = Path(r['video']).stem
        if k in need: hit[k] = round(r['meta']['rally'][-1]['hit_timestamp_second'] - int(k.rsplit('_', 2)[1]) / MAN[k]['source_fps'], 3)
    assert set(hit) == need
    # ---- 2. 프레임 추출
    jobs = [(e['clip'], 'C1', None) for e in tr] + [(e['clip'], m, hit[e['clip']]) for e in ev for m in ('A8', 'C1', 'B8')]
    jobs = sorted(set(jobs))   # 같은 (clip, 방식)은 한 번(학습·평가 클립은 겹치지 않음)
    man = {'A8': {}, 'C1': {}, 'B8': {}}
    with Pool(4) as p:
        for i, (clip, meth, m) in enumerate(p.imap_unordered(work, jobs, chunksize=8)):
            man[meth][clip] = m
            if i % 200 == 0: print('frames', i, len(jobs), flush=True)
    (E / 'data').mkdir()
    trc = {e['clip'] for e in tr}
    (E / 'data/manifest_train_C1.json').write_text(json.dumps({'rule': 'C1 8 frames, xf.save MAX_SIDE 640', 'clips': {c: man['C1'][c] for c in sorted(trc)}}, ensure_ascii=False))
    for m in ('A8', 'C1', 'B8'):
        (E / f'data/manifest_eval_{m}.json').write_text(json.dumps({'rule': f'{m} 8 frames, xf.save MAX_SIDE 640' + (' (B8 = 메타 타구 시각 기준, 타구 시각 미검증 진단용)' if m == 'B8' else ''),
                                                                    'clips': {e['clip']: man[m][e['clip']] for e in ev}}, ensure_ascii=False))
    # ---- 3. 학습 JSONL (TC = 확정 라벨, TS = 라벨 섞음)
    labs = [e['label'] for e in tr]; sh = labs[:]; random.Random(1205).shuffle(sh)
    for tag, L in (('TC', labs), ('TS', sh)):
        d = E / tag / 'data'; d.mkdir(parents=True)
        with open(d / 'train.jsonl', 'w') as f:
            for e, lab in zip(tr, L):   # server/point_winner 는 r1 train.py 의 로그용 집계 필드에만 쓰이는 자리표시(학습 정답 아님)
                f.write(json.dumps({'clip_id': e['clip'], 'match_id': mid(e['clip']), 'target': {'technique': lab, 'server': '-', 'point_winner': '-'}, 'true_label': e['label']}, ensure_ascii=False) + '\n')
        (d / 'frame_manifest.json').symlink_to(E / 'data/manifest_train_C1.json')
        (d / 'split.json').symlink_to((A / 'B/data/split.json').resolve())   # 경기 목록만(val/test 경기 ID) — 경기 분리 검사용
        for f in ('val.jsonl', 'test.jsonl'): (d / f).write_text('')   # test·val 클립 파일은 읽지 않는다(test-B 접근 금지). 경기 단위 검사는 split.json 으로 수행
    ts_stats = {'same_distribution': Counter(labs) == Counter(sh), 'label_kept_rate': round(sum(a == b for a, b in zip(labs, sh)) / len(labs), 3)}
    files = sorted([E / 'data/manifest_train_C1.json'] + [E / f'data/manifest_eval_{m}.json' for m in ('A8', 'C1', 'B8')] + [E / t / 'data/train.jsonl' for t in ('TC', 'TS')])
    hashes = {str(f.relative_to(E)): sha(f.read_bytes()) for f in files}
    pre = {'check': chk, 'ts_shuffle': ts_stats, 'prompt': PROMPT_TECH, 'classes': CLASSES, 'frame_offsets': OFF, 'hashes': hashes,
           'n_frame_dirs': {m: len(v) for m, v in man.items()}}
    (E / 'data/prepare_report.json').write_text(json.dumps(pre, ensure_ascii=False, indent=1))
    print('DONE', json.dumps(pre, ensure_ascii=False)[:3000])
