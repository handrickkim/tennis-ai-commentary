"""Oracle16 실험 1단계(CPU): 4조건 프레임 구성 + 검증 + 확인용 시트. GPU·추론 없음.

조건(모두 포인트별 장수 N = 기존 variable16 과 같음, 해상도·리사이즈·PNG 는 extract_frames_var.save 그대로):
  V16-R      : 기존 variable16 PNG 그대로(새로 만들지 않음, manifest 경로만 기록)
  TailDense  : 라벨 미사용. 끝 K장을 컷 전 4.0초 [e-1-120, e-1] 에 균등
  Oracle-C   : 사람 검수 타구 프레임 c 만 사용. c 직전·직후 + c 이후 ~ e-1 균등
  Oracle-C+E : c 와 종료 사건 프레임 E(착지·네트) 사용. E 빈칸이면 Oracle-C 와 같은 끝 구간(그렇게 기록)
공통 배치: q=N//4 시작(서브) 프레임 = variable16 의 앞 q장 그대로, 끝 K=N//2 장 = 조건별, 랠리 R=N-q-K 장 = 시작 끝 ~ 끝 구간 첫 프레임 사이 균등
불확실 행: c = 후보 범위 첫 프레임(1프레임 폭) — 민감도 분석용으로만 쓰고 표시해 둔다.

출력(이 폴더에만): config.json(사전 고정), frames/<cond>/<pid>/*.png, results/frame_manifest_<cond>.json,
                    results/frame_check.json, sheets/<pid>.jpg, sheets/index.md
사용: python -I -B make_frames.py
"""
from __future__ import annotations
import csv, hashlib, json, sys
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / 'fullmatch-zverev-alcaraz-20261123'))
import extract_frames_var as xf  # noqa: E402  (save: 긴 변 640, 32 배수, INTER_AREA, PNG)

LABELS = EXP / 'lastshot-feasibility-20261124/labels_human.csv'
REVIEW = EXP / 'lastshot-feasibility-20261124/review'
V3 = EXP / 'mm-retrain-prep-20261124'
VIEW = V3 / 'data/mm_events_v3_view.jsonl'
V16 = V3 / 'results/frame_manifest_variable16.json'
ADAPTER = V3 / 'runs/variable16/adapters/zverev_alcaraz_match_01'
CONDS = ('v16r', 'taildense', 'oracle_c', 'oracle_ce')
TAILDENSE_S = 4.0
CK, FK, CF, EK = 'certainty(확실/불확실/판단불가)', 'last_shot_frame', 'candidate_frames(불확실 시 후보 범위)', 'end_event_frame(착지·네트·위너 통과)'
RULES = {
    'frame_count': 'N = 기존 variable16 장수(8/12/16) — 비디오 토큰 수 동일',
    'layout': 'q=N//4 시작 프레임 = variable16 앞 q장 그대로 / K=N//2 끝 구간 = 조건별 / R=N-q-K 랠리 = 시작 마지막 ~ 끝 구간 첫 프레임 사이 균등(양끝 제외)',
    'taildense': f'끝 K장 = linspace(e-1-{TAILDENSE_S}s*fps, e-1, K) (시작 프레임과 겹치지 않게 하한 조정). 라벨 미사용',
    'oracle_c': 'N=16: c-9,c-3,c,c+3 + linspace(c+3,e-1,5)[1:] / N=12: c-6,c,c+3 + linspace(c+3,e-1,4)[1:] / N=8: c-3,c + linspace(c,e-1,3)[1:]',
    'oracle_ce': 'N=16: c-9,c-3,c,c+3,E-3,E,E+3,e-1 / N=12: c-6,c,c+3,E,round((E+e-1)/2),e-1 / N=8: c-3,c,E,e-1. E 빈칸이면 oracle_c 끝 구간',
    'fix_rule': '범위 밖은 [끝 구간 하한, e-1] 로 자르고, 중복으로 모자라면 가장 큰 간격의 중점을 채움(발생 시 기록)',
    'uncertain_rows': 'c = candidate_frames 첫 프레임. 주 평가(확실)에 섞지 않음',
    'resolution': 'extract_frames_var.save 그대로(긴 변 640, 32 배수, INTER_AREA, PNG 무손실)',
}


def sha(b): return hashlib.sha256(b).hexdigest()


def fill(idx, lo, hi, k):
    """중복 제거·범위 자르기 후 k 개가 될 때까지 가장 큰 간격의 중점을 넣는다."""
    s = sorted({min(max(int(i), lo), hi) for i in idx}); fixed = len(s) != len(idx)
    while len(s) < k:
        pts = [lo - 1] + s if s[0] > lo else s
        gaps = [(pts[j + 1] - pts[j], j) for j in range(len(pts) - 1)]
        g, j = max(gaps)
        if g < 2: raise RuntimeError('채울 자리 없음')
        s = sorted(set(s) | {(pts[j] + pts[j + 1]) // 2}); fixed = True
    assert len(s) == k
    return s, fixed


def tail_of(cond, N, c, E, e, lo):
    last = e - 1
    lin = lambda a, b, n: [int(round(x)) for x in np.linspace(a, b, n)]
    if cond == 'taildense':
        return lin(max(lo, last - int(TAILDENSE_S * 30)), last, N // 2)
    if cond == 'oracle_ce' and E is not None:
        return {16: [c - 9, c - 3, c, c + 3, E - 3, E, E + 3, last], 12: [c - 6, c, c + 3, E, round((E + last) / 2), last],
                8: [c - 3, c, E, last]}[N]
    return {16: [c - 9, c - 3, c, c + 3] + lin(c + 3, last, 5)[1:], 12: [c - 6, c, c + 3] + lin(c + 3, last, 4)[1:],
            8: [c - 3, c] + lin(c, last, 3)[1:]}[N]


def build(cond, v16idx, c, E, a, e):
    N = len(v16idx); q, K = N // 4, N // 2; R = N - q - K
    head = v16idx[:q]; lo = head[-1] + R + 1
    tail, fixed = fill(tail_of(cond, N, c, E, e, lo), lo, e - 1, K)
    mid = [int(round(x)) for x in np.linspace(head[-1], tail[0], R + 2)[1:-1]]
    idx = head + mid + tail
    assert idx == sorted(idx) and len(set(idx)) == N and a <= idx[0] and idx[-1] == e - 1, (cond, idx)
    return idx, fixed


def avi_match(cap_mp4, avi, f, first):
    """원본 MP4 프레임 f 가 검수 AVI 의 (f-first)번째 프레임과 가장 닮았는지(±2 프레임 중) — 왼쪽 위 번호 표시 영역 제외."""
    def gray(img): g = cv2.cvtColor(cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32); g[:30, :160] = 0; return g
    avi.set(cv2.CAP_PROP_POS_FRAMES, f - first); ok, ref = avi.read(); assert ok
    r = gray(ref); errs = {}
    for d in range(-2, 3):
        cap_mp4.set(cv2.CAP_PROP_POS_FRAMES, f + d); ok, im = cap_mp4.read(); assert ok
        errs[d] = round(float(np.mean(np.abs(gray(im) - r))), 3)
    best = min(errs.values())
    # 원본에 같은 프레임이 연속으로 들어 있으면(중복 프레임) 오차가 같음 → 0 이 최소값과 같으면 일치로 본다
    return {'offset0_is_best': errs[0] <= best + 1e-3, 'tied_with': [d for d, v in errs.items() if d and v <= best + 1e-3], 'errors': errs}


def sheet(pid, rows, path, tw=150):
    tiles = []
    for name, frames, marks in rows:
        row = []
        for f in frames:
            im = cv2.imread(f['file']); h = int(im.shape[0] * tw / im.shape[1]); im = cv2.resize(im, (tw, h), interpolation=cv2.INTER_AREA)
            tag = marks.get(f['source_index'], '')
            cv2.rectangle(im, (0, 0), (tw, 16), (0, 0, 0), -1)
            cv2.putText(im, f"#{f['source_index']} {tag}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255) if tag else (255, 255, 255), 1)
            row.append(im)
        lab = np.zeros((h, 110, 3), np.uint8); cv2.putText(lab, name, (4, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(np.hstack([lab] + row))
    cv2.imwrite(str(path), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    cfg_p = HERE / 'config.json'
    labels_b = LABELS.read_bytes(); v16_b = V16.read_bytes()
    adapter = {p.name: sha(p.read_bytes()) for p in sorted(ADAPTER.iterdir()) if p.is_file()}
    cfg = {'experiment': 'oracle16-20261125 — 마지막 타구 시점 정보가 v3 종료 방식 예측에 도움이 되는가(개발용, ZA 24포인트)',
           'conditions': list(CONDS), 'rules': RULES, 'taildense_seconds': TAILDENSE_S,
           'labels': str(LABELS), 'labels_sha256': sha(labels_b), 'v16_manifest_sha256': sha(v16_b), 'view_sha256': sha(VIEW.read_bytes()),
           'adapter_dir': str(ADAPTER), 'adapter_sha256': adapter,
           'inference_plan': {'adapter': 'zverev_alcaraz_match_01 (M01–M04 로 학습, ZA 미학습)', 'prompt_generation_resolution': 'v3 config 그대로',
                              'decoding': ['free greedy (주)', 'constrained (finish-analysis 제약·gate 7.9s 그대로, 보조)'],
                              'reproduction_gate': 'V16-R free/constrained 출력이 기존 저장 출력과 24/24 문자열 일치해야 다른 조건 추론 진행',
                              'primary': '확실 17 — oracle_c vs taildense, oracle_c vs v16r 종료 방식 정확도(짝지은 정확 부호검정)',
                              'secondary': '서비스 위너 예측 수, 득점 선수 정확도, 불확실 7 민감도', 'gpu': '별도 승인 후'}}
    if cfg_p.exists():
        old = json.loads(cfg_p.read_text())
        if old != cfg: raise SystemExit('config.json 이 이미 있고 내용이 다름 — 덮어쓰지 않음')
    else:
        cfg_p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1))

    labels = {r['point_id']: r for r in csv.DictReader(open(LABELS, encoding='utf-8-sig'))}
    view = {r['clip_id']: r for r in (json.loads(l) for l in VIEW.read_text().splitlines() if l.strip())}
    v16 = json.loads(v16_b)['clips']
    man = {c: {'settings': {'condition': c, 'rules': RULES, 'labels_sha256': cfg['labels_sha256']}, 'clips': {}} for c in CONDS}
    checks = {'points': {}}; caps = {}
    (HERE / 'sheets').mkdir(exist_ok=True)
    for pid, l in labels.items():
        r = view[pid]; a, e = r['window']; fps = r['source_fps']
        cert = l[CK].strip(); c = int(l[FK]) if l[FK].strip() else int(l[CF].split('-')[0])
        E = int(l[EK]) if l[EK].strip() else None
        assert int(l['video_first_frame']) >= a and int(l['video_last_frame']) == e - 1, pid
        v16c = v16[pid]; v16idx = [f['source_index'] for f in v16c['frames']]
        cap = caps.setdefault(r['video_path'], cv2.VideoCapture(r['video_path']))
        ck = {'certainty': cert, 'c': c, 'E': E, 'window': [a, e], 'N': len(v16idx), 'v16_rgb_reproduced': 0, 'fixes': {}}
        # 1) variable16 다시 디코딩 → 저장된 RGB 해시와 같은지(디코딩·리사이즈 경로 재현성)
        tmp = HERE / 'frames/_v16_recheck' / pid; tmp.mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(v16c['frames']):
            g, _ = xf.save(cap, f['source_index'], tmp / f'{k:02d}.png', fps)
            ck['v16_rgb_reproduced'] += g['rgb_sha256'] == f['rgb_sha256']
        man['v16r']['clips'][pid] = {**{k: v16c[k] for k in ('source_frames', 'source_fps')}, 'frames': v16c['frames']}
        rows = [('V16-R', v16c['frames'])]
        for cond in CONDS[1:]:
            idx, fixed = build(cond, v16idx, c, E, a, e)
            if fixed: ck['fixes'][cond] = True
            d = HERE / 'frames' / cond / pid; d.mkdir(parents=True, exist_ok=True)
            frames = [xf.save(cap, i, d / f'f{k:02d}_{i:05d}.png', fps)[0] for k, i in enumerate(idx)]
            same = {f['source_index']: f['rgb_sha256'] for f in v16c['frames']}
            ck.setdefault('shared_with_v16_rgb_equal', {})[cond] = all(f['rgb_sha256'] == same[f['source_index']] for f in frames if f['source_index'] in same)
            assert idx[:len(v16idx) // 4] == v16idx[:len(v16idx) // 4]
            man[cond]['clips'][pid] = {'source_frames': r['source_frames'], 'source_fps': fps, 'frames': frames,
                                       'rule': {'c': c if cond != 'taildense' else None, 'E': E if cond == 'oracle_ce' else None}}
            rows.append(({'taildense': 'TailDense', 'oracle_c': 'Oracle-C', 'oracle_ce': 'Oracle-C+E'}[cond], frames))
        # 2) 조건별 c·E 근접도
        for name, frames in rows:
            s = [f['source_index'] for f in frames]
            ck.setdefault('nearest', {})[name] = {'to_c': min((i - c for i in s), key=abs), 'to_E': None if E is None else min((i - E for i in s), key=abs),
                                                  'tail_offsets_from_c': [i - c for i in s[len(s) - len(s) // 2:]]}
        # 3) 사람 라벨 프레임 번호 ↔ 원본 MP4 프레임 대응(검수 AVI 와 비교)
        avi = cv2.VideoCapture(str(REVIEW / f'{pid}.avi')); first = int(l['video_first_frame'])
        ck['label_frame_match'] = {'c': avi_match(cap, avi, c, first), **({'E': avi_match(cap, avi, E, first)} if E else {})}
        avi.release()
        checks['points'][pid] = ck
        marks = {c: 'c', e - 1: 'cut', **({E: 'E'} if E else {})}
        sheet(pid, [(n, f, marks) for n, f in rows], HERE / 'sheets' / f'{pid}.jpg')
    for cond in CONDS:
        (HERE / 'results').mkdir(exist_ok=True)
        (HERE / f'results/frame_manifest_{cond}.json').write_text(json.dumps(man[cond], ensure_ascii=False, indent=1))
    P = checks['points']
    checks['summary'] = {
        'points': len(P), 'certain': sum(p['certainty'] == '확실' for p in P.values()),
        'v16_rgb_reproduced': f"{sum(p['v16_rgb_reproduced'] for p in P.values())}/{sum(p['N'] for p in P.values())}",
        'shared_frames_rgb_equal_all': all(all(p['shared_with_v16_rgb_equal'].values()) for p in P.values()),
        'label_c_offset0_best': f"{sum(p['label_frame_match']['c']['offset0_is_best'] for p in P.values())}/{len(P)}",
        'label_E_offset0_best': f"{sum(p['label_frame_match']['E']['offset0_is_best'] for p in P.values() if 'E' in p['label_frame_match'])}/{sum('E' in p['label_frame_match'] for p in P.values())}",
        'label_ties_duplicate_source_frames': {f'{pid}.{k}': v['tied_with'] for pid, p in P.items() for k, v in p['label_frame_match'].items() if v['tied_with']},
        'fix_rule_used': {pid: p['fixes'] for pid, p in P.items() if p['fixes']},
        'E_missing': [pid for pid, p in P.items() if p['E'] is None],
        **{f'{n}_frame_within_3f_of_c': f"{sum(abs(p['nearest'][n]['to_c']) <= 3 for p in P.values())}/{len(P)}" for n in ('V16-R', 'TailDense', 'Oracle-C', 'Oracle-C+E')},
        **{f'{n}_frame_within_3f_of_E': f"{sum(p['E'] is not None and abs(p['nearest'][n]['to_E']) <= 3 for p in P.values())}/{sum(p['E'] is not None for p in P.values())}" for n in ('V16-R', 'TailDense', 'Oracle-C', 'Oracle-C+E')},
    }
    checks['manifest_sha256'] = {c: sha((HERE / f'results/frame_manifest_{c}.json').read_bytes()) for c in CONDS}
    (HERE / 'results/frame_check.json').write_text(json.dumps(checks, ensure_ascii=False, indent=1))
    lines = ['# 프레임 시트 (행: V16-R / TailDense / Oracle-C / Oracle-C+E, 노란 표시: c=사람 검수 타구, E=종료 사건, cut=마지막 프레임)', '',
             '| 포인트 | 확실성 | N | c | E | 시트 |', '|---|---|---|---|---|---|']
    for pid, p in P.items():
        lines.append(f"| {pid} | {p['certainty']} | {p['N']} | {p['c']} | {p['E'] or '—'} | [{pid}.jpg]({pid}.jpg) |")
    (HERE / 'sheets/index.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(checks['summary'], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
