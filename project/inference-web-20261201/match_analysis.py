"""전체 경기(세트) 영상 분석: 자동 포인트 분할(AF v2 분할기 재사용) → 포인트별 variable16 → 순차 추론 → 5항목 → v2 해설 → 타임라인.

- 분할: 기존 두 규칙을 재사용한다. ZA 규칙(fullmatch segment_points.py: court_score ≥ 0.90, 채도 높은 코트)과
  AF v2(experiments/af-independent-eval-20261125/scripts/segment_af_v2.segment() 를 수정 없이 호출, 회녹색 코트). 기본은 둘 다 돌려 후보가 많은 쪽.
  필요한 probe(npz: 장면 전환 거리 dist, 재생 시각 t_ms)는 probe_af.py 와 같은 방식(순차 디코딩, 64×36 HSV 히스토그램 Bhattacharyya)으로
  작업 폴더에 만들고 모듈의 ROOT 를 작업 폴더로 바꿔 읽게 한다.
  점수판 신호(점수 변경·점수판 없음)는 AF 중계 화면 위치 전용이므로 다른 영상에는 쓰지 않는다(빈 신호 → M2·M4·M5 보정 없음).
  코트 판정 색 범위(court_af)는 토리노 실내 코트 기준으로 조정된 값이다 → 다른 코트·중계에서는 분할 품질 미검증.
- 신뢰도 'excluded'(리플레이·클로즈업) 구간은 분석하지 않는다. 'review' 는 분석하되 표시한다.
- 포인트별 실패(프레임·추론·해설)는 기록하고 다음 포인트로 넘어간다.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import cv2, numpy as np
X = Path(__file__).resolve().parents[1] / 'experiments'
AFS = X / 'af-independent-eval-20261125/scripts'
for p in (AFS, X / 'multimodal-smoke-20261122-1160ee81', X / 'fullmatch-zverev-alcaraz-20261123'):
    sys.path.insert(0, str(p))


def _court_score():
    """12-05 수정: 'extract_frames' 이름이 tennisvl-qlora/scripts/extract_frames.py 와 겹친다. 모델 적재(evaluate.py)가 그 폴더를 sys.path 맨 앞에 넣으면
    이름 import 가 엉뚱한 파일을 찾아 ImportError 가 났다(첫 분석이 포인트 추론일 때). 같은 파일을 경로로 직접 적재한다(내용·동작 동일)."""
    import importlib.util
    name = 'mm_smoke_extract_frames'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, X / 'multimodal-smoke-20261122-1160ee81/extract_frames.py')
        m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return sys.modules[name].court_score


def probe(path, out_npz, progress=None):
    from probe_videos import hist          # probe_af.py·probe_full.py 와 같은 히스토그램
    court_score = _court_score()            # ZA 분할기(fullmatch segment_points.py)의 코트 화면 점수
    cap = cv2.VideoCapture(str(path)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1; H, T, Cs = [], [], []; i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        T.append(cap.get(cv2.CAP_PROP_POS_MSEC)); H.append(hist(cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA))); Cs.append(court_score(f)); i += 1
        if progress and i % 500 == 0: progress('probe', i / n)
    cap.release()
    if len(H) < 30: raise ValueError('영상 프레임을 읽을 수 없습니다.')
    H = np.stack(H); d = np.r_[0, [cv2.compareHist(H[k - 1], H[k], cv2.HISTCMP_BHATTACHARYYA) for k in range(1, len(H))]]
    np.savez_compressed(out_npz, dist=d, t_ms=np.array(T), court=np.array(Cs)); return len(H), T[-1] / 1000


def segment_za(npz):
    """fullmatch-zverev-alcaraz-20261123/segment_points.py 와 같은 규칙(그 파일은 main 안에 경로가 고정돼 import 불가 → 규칙만 그대로 적용):
    장면 전환(Bhattacharyya > 0.35) 사이 구간 중 court_score 중앙값 ≥ 0.90 이고 2.5초 이상 → 포인트 후보, 종료 후 = min(+5초, 다음 후보 시작)."""
    z = np.load(npz); d, c, t = z['dist'], z['court'], z['t_ms'] / 1000.0; n = len(d); fps = 1.0 / float(np.median(np.diff(t)))
    b = [0] + [int(i) for i in np.where(d > 0.35)[0]] + [n]
    court = [(a, e) for a, e in zip(b, b[1:]) if e > a and np.median(c[a:e]) >= 0.90 and (e - a) / fps >= 2.5]
    pts = []
    for k, (a, e) in enumerate(court):
        s, en = float(t[a]), float(t[e - 1] + 1.0 / fps); nxt = float(t[court[k + 1][0]]) if k + 1 < len(court) else float(t[-1])
        pts.append({'frame_window': [a, e], 'start_seconds': round(s, 3), 'end_seconds': round(en, 3), 'play_seconds': round(en - s, 2),
                    'post_end_seconds': round(max(en, min(en + 5.0, nxt)), 3), 'confidence': 'high', 'reasons': []})
    return pts


PLAUSIBLE = (3.0, 40.0)   # 포인트 1개 길이로 그럴듯한 범위(초). 기존 분할기의 R1(짧은 구간 3초)·R2(긴 구간 40초) 기준과 같음


def plausibility(pts, dur):
    """규칙 선택 참고 정보(정답 미사용): 구간 수, 그럴듯한 길이 수, 중앙 길이, 영상 대비 포인트 시간 비율, 겹침 수."""
    L = [p['end_seconds'] - p['start_seconds'] for p in pts]; srt = sorted((p['start_seconds'], p['end_seconds']) for p in pts)
    ov = sum(1 for (a, b), (c, d) in zip(srt, srt[1:]) if c < b - 0.05)
    return {'segments': len(pts), 'plausible_len': sum(PLAUSIBLE[0] <= x <= PLAUSIBLE[1] for x in L), 'median_len_s': round(float(np.median(L)), 1) if L else None,
            'coverage': round(sum(L) / dur, 3) if dur else None, 'overlaps': ov}


def choose_rule(rules, dur):
    """자동 선택(개발 단계 휴리스틱): 길이가 그럴듯한(3–40초) 구간 수 − 겹침 수가 큰 규칙, 동점이면 ZA.
    근거가 중계 2종뿐이므로 화면에서 규칙을 직접 고를 수 있게 한다(method='za'|'af')."""
    sc = {k: plausibility(v, dur) for k, v in rules.items()}
    best = max(sc, key=lambda k: (sc[k]['plausible_len'] - sc[k]['overlaps'], k == 'za'))
    return best, sc


def segment_all(path, work, progress=None):
    import segment_af_v2 as SEG   # 수정 없이 사용(ROOT 만 작업 폴더로)
    (work / 'results').mkdir(parents=True, exist_ok=True)
    n, dur = probe(path, work / 'results/probe_M.npz', progress)
    if progress: progress('segment', 0.0)
    rules = {'za': segment_za(work / 'results/probe_M.npz')}
    SEG.ROOT = work; sig = {'absent_spans': [], 'score_changes': [], 'score_runs': [], 'duration': dur}
    rules['af'] = SEG.segment('M', path, sig)[0]
    return {'frames': n, 'duration': dur, 'rules': rules}


def segment(path, work, progress=None, method='auto'):
    """method: 'auto'(choose_rule) | 'za' | 'af'. 두 규칙 결과를 모두 segments.json 에 기록(자동 분할 원본, 이후 수정하지 않음)."""
    R = segment_all(path, work, progress); dur = R['duration']
    kept = {k: [p for p in v if p['confidence'] != 'excluded'] for k, v in R['rules'].items()}
    auto, sc = choose_rule(kept, dur); chosen = auto if method == 'auto' else method
    if chosen not in R['rules']: raise ValueError(f'분할 규칙 값 오류: {method}')
    pts = R['rules'][chosen]
    for k, p in enumerate(pts, 1): p['point_id'] = f'P{k:03d}'; p['origin'] = 'auto'
    (work / 'segments.json').write_text(json.dumps({'source': str(path), 'frames': R['frames'], 'duration': dur, 'method': method, 'chosen': chosen, 'auto_choice': auto,
                                                    'rule_summary': sc, 'rules': {'za': 'fullmatch segment_points 규칙(court_score)', 'af': 'af-independent-eval segment_af_v2(점수판 신호 끔)'},
                                                    'points': pts, 'all_rules': R['rules']}, ensure_ascii=False, indent=1))
    return pts, dur, chosen


def extract_point(cap, fps, a, e, out):
    import extract_frames_var as xf
    xf.var_count = lambda T: min(8 if T <= 5 else 12 if T <= 10 else 16 if T <= 20 else 24 if T <= 25 else 32, 16)
    idx, info = xf.var_indices(a, e, fps); out.mkdir(parents=True, exist_ok=True)
    frames = [xf.save(cap, i, out / f'f{k:02d}_{i:07d}.png', fps)[0] for k, i in enumerate(idx)]
    return {'frames': frames, 'source_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 'source_fps': fps, 'rule': {k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()}}


def analyze_points(path, work, pts, backend, commentary, revision, progress=None):
    """선택한(유효) 포인트만 순차 분석 → point_results/<pid>.json. 실패는 그 포인트에만 기록하고 계속."""
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); (work / 'point_results').mkdir(exist_ok=True); fails = 0
    for k, p in enumerate(pts):
        if progress: progress('points', k / max(1, len(pts)), done=k, total=len(pts))
        rec = {'point_id': p['point_id'], 'segment': [p['start_seconds'], p['end_seconds']], 'segment_revision': revision, 'origin': p['origin'], 'at': time.strftime('%F %T')}
        try:
            a, e = p['frame_window'] if p.get('frame_window') else (round(p['start_seconds'] * fps), round(p['end_seconds'] * fps))
            if e - a < 8: raise ValueError(f'구간 프레임 부족 {e - a}')
            clip = extract_point(cap, fps, a, e, work / 'frames' / f"{p['point_id']}_r{revision}")
            r = backend.predict(clip, f"{path.name}:{p['point_id']}:{p['start_seconds']}"); c = commentary(r['pred'] or {}, p['point_id'])
            rec.update(status='ok', frames=len(clip['frames']), match_info=r['pred'], parsed=r['parsed'], raw_output=r['raw_output'], mock=r['mock'], commentary=c)
        except Exception as ex:
            rec.update(status='failed', error=f'{type(ex).__name__}: {str(ex)[:200]}'); fails += 1
        (work / 'point_results' / f"{p['point_id']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    cap.release()
    if progress: progress('points', 1.0, done=len(pts), total=len(pts))
    return fails


def build_timeline(work, source_name, backend_name):
    from segment_edit import MatchSegments
    M = MatchSegments(work); eff = M.effective(); seg = json.loads((work / 'segments.json').read_text())
    pts = list(eff.values()); res = [p['result'] for p in pts if p.get('result')]
    tl = {'source': source_name, 'duration_seconds': round(M.dur, 1), 'segmenter': seg['chosen'], 'segmenter_method': seg['method'], 'auto_choice': seg['auto_choice'],
          'rule_summary': seg['rule_summary'], 'segment_revision': M.user['revision'],
          'counts': {'auto': sum(p['origin'] == 'auto' for p in pts), 'auto_adjusted': sum(p['origin'] == 'auto_adjusted' for p in pts), 'user_added': sum(p['origin'] == 'user_added' for p in pts),
                     'active': sum(p['state'] == 'active' for p in pts), 'deleted': sum(p['state'] == 'deleted' for p in pts), 'excluded_by_rule': sum(p['state'] == 'excluded' for p in pts),
                     'analyzed': sum(1 for r in res if r['status'] == 'ok'), 'failed': sum(1 for r in res if r['status'] == 'failed'), 'stale': sum(bool(p.get('result_stale')) for p in pts)},
          'mock': any(r.get('mock') for r in res) if res else backend_name == 'mock', 'points': pts,
          'notes': ['자동 분할: 기존 ZA(court_score)·AF v2(회녹색 코트) 규칙. 자동 모드는 길이 3–40초 구간 수 − 겹침 수가 큰 규칙(개발 단계 휴리스틱).',
                    '두 중계 외의 코트·중계에서는 분할 품질이 검증되지 않았다. 구간은 사용자가 수정·추가·삭제할 수 있고 기록은 segments_user.json 에 남는다.']}
    (work / 'timeline.json').write_text(json.dumps(tl, ensure_ascii=False, indent=1)); return tl


def analyze(path, work, backend, commentary, progress=None, method='auto', analyze_now=True):
    """분할 → (analyze_now 면) 유효 포인트 전체 분석 → 타임라인."""
    from segment_edit import MatchSegments
    segment(path, work, progress, method)
    if analyze_now:
        M = MatchSegments(work); analyze_points(path, work, M.targets('all'), backend, commentary, M.user['revision'], progress)
    return build_timeline(work, path.name, getattr(backend, 'name', ''))
