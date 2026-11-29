"""ZA 적응 재학습 사전 점검(읽기만, GPU 없음). 출력: results/data_audit.json, results/data_audit.md
- 묶음: train44(M01–M04 18 + ADD 26), ZA_S1(추가 후보 30), ZA_S2(탐색적 평가 50)
- 분포: 종료 방식, 랠리 3종(위너·아웃·네트), 서브 종료 비율, 서브·득점 선수, 길이 × 종료 방식
- 누수: clip_id, 원본 영상 + 시간 구간 겹침, 프레임 RGB 해시, dHash 근접 중복, A 학습 목록에 ZA 포함 여부
- 편향 요인: 출처별 클래스, NET*/OUT* 파일명 × 라벨, 길이 단독 분리 가능성, 출력 토큰화(finish_type 값 첫 토큰)
"""
from __future__ import annotations
import hashlib, json, statistics as st, sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PREP = EXP / 'mm-retrain-prep-20261124'
VIEW = PREP / 'data/mm_events_v3_view.jsonl'
MAN = PREP / 'results/frame_manifest_variable16.json'
REPORT_A = PREP / 'runs/variable16/folds/zverev_alcaraz_match_01/training_report.json'
EXCLUDED = set(json.loads((PREP / 'config.json').read_text())['excluded_clips'])
RALLY = ('위너', '아웃', '네트 실수'); SERVE = ('서비스 위너', '서브 에이스', '더블폴트')


def sha(b): return hashlib.sha256(b).hexdigest()
def dur(r): return (r['window'][1] - r['window'][0]) / r['source_fps']


def group(r):
    if r['clip_id'] in EXCLUDED: return None
    if r['session_id'] != 'zverev_alcaraz_match_01': return 'train44'
    return 'ZA_S1' if r['set_id'] == 'set_01' else 'ZA_S2'


def dist(rs):
    n = len(rs); f = Counter(r['finish_type'] for r in rs)
    d = defaultdict(list)
    for r in rs: d[r['finish_type']].append(dur(r))
    return {'n': n, 'finish': dict(f), 'rally3': {k: f.get(k, 0) for k in RALLY}, 'serve_end3': {k: f.get(k, 0) for k in SERVE},
            'service_winner_ratio': round(f.get('서비스 위너', 0) / n, 3), 'serve_end_ratio': round(sum(f.get(k, 0) for k in SERVE) / n, 3),
            'server': dict(Counter(r['server_position'] for r in rs)), 'point_winner': dict(Counter(r['point_winner'] for r in rs)),
            'server_won': sum(r['server_position'] == r['point_winner'] for r in rs),
            'duration_by_finish': {k: {'n': len(v), 'median': round(st.median(v), 1), 'min': round(min(v), 1), 'max': round(max(v), 1)} for k, v in sorted(d.items())},
            'by_source': dict(Counter(r['data_source'] for r in rs))}


def length_separability(rs):
    """서브 종료 3종 vs 랠리 3종을 길이 하나로 나눌 때 최고 정확도(학습 데이터 기술 통계, 모델·평가에 쓰지 않음)."""
    xs = sorted((dur(r), r['finish_type'] in SERVE) for r in rs); best = (0, None)
    for t in sorted({x for x, _ in xs}):
        acc = sum((x <= t) == s for x, s in xs) / len(xs); best = max(best, (acc, t))
    return {'best_acc': round(best[0], 3), 'threshold_s': best[1]}


def main():
    rows = [json.loads(l) for l in VIEW.read_text().splitlines() if l.strip()]
    G = defaultdict(list)
    for r in rows:
        g = group(r)
        if g: G[g].append(r)
    res = {'inputs_sha256': {'view': sha(VIEW.read_bytes()), 'v16_manifest': sha(MAN.read_bytes())}, 'excluded': sorted(EXCLUDED),
           'groups': {g: dist(rs) for g, rs in G.items()}}
    res['groups']['train44_M18'] = dist([r for r in G['train44'] if r['data_source'] == 'original_18'])
    res['groups']['train44_ADD26'] = dist([r for r in G['train44'] if r['data_source'] == 'additional_28'])
    res['groups']['B_train74'] = dist(G['train44'] + G['ZA_S1'])
    # ---- 누수
    ids = {g: {r['clip_id'] for r in rs} for g, rs in G.items()}
    vids = {g: {r['video_path'] for r in rs} for g, rs in G.items()}
    lk = {'clip_id_overlap': {f'{a}&{b}': sorted(ids[a] & ids[b]) for a, b in (('ZA_S2', 'ZA_S1'), ('ZA_S2', 'train44'), ('ZA_S1', 'train44'))},
          'video_file_overlap': {f'{a}&{b}': sorted(vids[a] & vids[b]) for a, b in (('ZA_S2', 'ZA_S1'), ('ZA_S2', 'train44'), ('ZA_S1', 'train44'))}}
    ov = []   # 같은 영상 파일 안 시간 구간 겹침(모든 묶음 합쳐서)
    byv = defaultdict(list)
    for g, rs in G.items():
        for r in rs: byv[r['video_path']].append((r['window'][0], r['window'][1], r['clip_id'], g))
    for v, L in byv.items():
        L.sort()
        for (a1, e1, c1, g1), (a2, e2, c2, g2) in zip(L, L[1:]):
            if a2 < e1: ov.append({'video': Path(v).name, 'a': c1, 'b': c2, 'groups': [g1, g2], 'overlap_frames': e1 - a2})
    lk['window_overlap_same_video'] = ov
    man = json.loads(MAN.read_text())['clips']
    rgb = {g: {f['rgb_sha256'] for r in rs for f in man[r['clip_id']]['frames']} for g, rs in G.items()}
    lk['frame_rgb_overlap'] = {f'{a}&{b}': len(rgb[a] & rgb[b]) for a, b in (('ZA_S2', 'ZA_S1'), ('ZA_S2', 'train44'), ('ZA_S1', 'train44'))}

    def dh(p):
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE); s = cv2.resize(im, (17, 16), interpolation=cv2.INTER_AREA); return np.packbits((s[:, 1:] > s[:, :-1]).flatten())
    H = {g: [(r['clip_id'], f['source_index'], dh(f['file'])) for r in rs for f in man[r['clip_id']]['frames']] for g, rs in G.items()}
    near = {}
    for a, b in (('ZA_S2', 'ZA_S1'), ('ZA_S2', 'train44'), ('ZA_S1', 'train44')):
        B = np.array([x[2] for x in H[b]]); best = []
        for c, i, h in H[a]:
            d = np.unpackbits(B ^ h, axis=1).sum(1); j = int(d.argmin()); best.append((int(d[j]), c, i, H[b][j][0], H[b][j][1]))
        best.sort(); near[f'{a}&{b}'] = {'min_dhash_bits_of_256': best[0][0], 'closest5': best[:5]}
    lk['near_duplicate_dhash'] = near
    lk['near_duplicate_visual_check'] = '상위 쌍 육안 확인: ZA S2–S1 은 같은 카메라의 다른 포인트(점수 다름), S1–ADD_17·S2–ADD_08 은 같은 대회·중계(ATP Finals 토리노)의 다른 선수 경기'
    rep = json.loads(REPORT_A.read_text())
    lk['adapter_A_training_ids'] = {'count': rep['train_count'], 'contains_ZA': sorted(i for i in rep['train_ids'] if i.startswith('ZA_')),
                                   'equals_train44': sorted(rep['train_ids']) == sorted(ids['train44'])}
    res['leakage'] = lk
    # ---- 편향 요인
    tr = G['train44']
    res['bias'] = {
        'source_x_finish': {s: dict(Counter(r['finish_type'] for r in tr if r['data_source'] == s)) for s in ('original_18', 'additional_28')},
        'add_filename_x_label': {r['clip_id']: [Path(r['video_path']).stem, r['finish_type']] for r in tr if r['data_source'] == 'additional_28'},
        'service_winner_from_NET_or_OUT_named_clips': sum(Path(r['video_path']).stem.upper().startswith(('NET', 'OUT')) for r in tr if r['finish_type'] == '서비스 위너'),
        'length_only_serve_vs_rally': {g: length_separability(G[g]) for g in ('train44', 'ZA_S1', 'ZA_S2')},
    }
    # 출력 표현: 학습 목표 JSON 에서 finish_type 값의 첫 토큰(토크나이저만 로컬 캐시에서 읽음, 다운로드 없음)
    try:
        sys.path.insert(0, str(EXP / 'finetune-20261121-d9de859ba5'))
        import common as ft
        tok = ft.load_processor().tokenizer
        res['bias']['finish_value_tokens'] = {f: tok.tokenize(f'"finish_type":"{f}"}}')[-6:] for f in RALLY + SERVE}
        res['bias']['winner_value_tokens'] = {w: tok.tokenize(f'"point_winner":"{w}"')[-4:] for w in ('위쪽', '아래쪽')}
    except Exception as e:   # noqa: BLE001
        res['bias']['finish_value_tokens'] = f'토크나이저 로드 실패: {e}'
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results/data_audit.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != 'groups'}, ensure_ascii=False, indent=1, default=str)[:6000])
    for g in ('train44', 'train44_M18', 'train44_ADD26', 'ZA_S1', 'B_train74', 'ZA_S2'):
        d = res['groups'][g]; print(g, d['n'], d['rally3'], d['serve_end3'], 'SW', d['service_winner_ratio'], 'serveEnd', d['serve_end_ratio'], 'server', d['server'], 'winner', d['point_winner'], 'server_won', d['server_won'])


if __name__ == '__main__':
    main()
