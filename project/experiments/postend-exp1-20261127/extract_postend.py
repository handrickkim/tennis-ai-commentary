"""실험 1 프레임 추출(CPU, 원본 영상 읽기만, 정답 라벨 미사용) → frames/<clip>/, manifest_postend.json

바꾸는 것 하나: 입력 구간 끝  e' = min(e + 2.0초, 다음 포인트 시작 − 0.1초, 영상 끝)
유지: 프레임 수 N = var_count16(기존 길이 T = (e−a)/fps) (8/12/16), 배치 규칙 = extract_frames_var.var_indices(a, e', fps) 그대로(N 만 기존 값으로 고정),
      해상도 = xf.save(긴 변 640, 32 배수, INTER_AREA), 프레임 시각 메타데이터 방식(기존 18 = 클립 기준 번호, ZA·추가 영상 = 파일 기준 번호)
영상·다음 포인트 시작:
  ZA 80      : 세트 전체 영상, 다음 시작 = fullmatch points.json 같은 세트 다음 후보 시작(za_eval 과 같은 정의)
  기존 18    : 클립 파일에는 구간 뒤 화면이 없어 원본 경기 영상(match-points selected_candidates 의 source, start_source_frame)에서 추출.
               다음 시작 = 같은 원본의 다음 후보 시작. 프레임 번호는 기존처럼 클립 기준(start_source_frame 을 뺀 값)
  추가 26    : 포인트 하나짜리 파일, 다음 포인트 없음 → 파일 끝까지
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import cv2

HERE = Path(__file__).resolve().parent; EXP = HERE.parent; PROJ = EXP.parent
sys.path.insert(0, str(EXP / 'fullmatch-zverev-alcaraz-20261123')); sys.path.insert(0, str(EXP / 'mm-retrain-prep-20261124'))
import extract_frames_var as xf  # noqa: E402
VIEW = EXP / 'za-adapt-20261125/data/view_za_split.jsonl'
BASE_MAN = EXP / 'mm-retrain-prep-20261124/results/frame_manifest_variable16.json'
POST_S, GAP_S = 2.0, 0.1
MANUAL = json.loads((HERE / 'manual_boundary/manual_boundaries.json').read_text())['boundaries']
sha = lambda b: hashlib.sha256(b).hexdigest()


def var_count16(T):   # prepare_v3.var_count16 그대로
    return min(8 if T <= 5 else 12 if T <= 10 else 16 if T <= 20 else 24 if T <= 25 else 32, 16)


def plan():
    rows = [json.loads(l) for l in VIEW.read_text().splitlines() if l.strip()]
    cand = {c['clip_id']: c for c in json.loads((PROJ / 'match-points-20261120-xN9aCS/selected_candidates.json').read_text())}
    allc = json.loads((EXP / 'fullmatch-zverev-alcaraz-20261123/results/points.json').read_text())['points']
    out = {}
    for r in rows:
        cid = r['clip_id']; fps = r['source_fps']; w0, w1 = r['window']
        if cid.startswith('ZA_'):   # view_za_split 의 ZA session_id 는 분할 이름(za_set2_eval 등)이므로 clip_id 로 판별 (v0 버그 수정)
            video, off, total = r['video_path'], 0, r['source_frames']
            nx = [c['window'][0] for c in allc if c['set_id'] == r['set_id'] and c['window'][0] > w0]; nxt = min(nx) if nx else None
        elif r['data_source'] == 'original_18':
            c = cand[cid]; video, off = c['source'], c['start_source_frame']
            cap = cv2.VideoCapture(video); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
            nx = [o['start_source_frame'] for o in cand.values() if o['source'] == video and o['start_source_frame'] > off + w0]; nxt = min(nx) if nx else None
        else:
            video, off, total, nxt = r['video_path'], 0, r['source_frames'], None
        a, e = off + w0, off + w1
        mb = MANUAL.get(cid)
        if mb is not None:   # 비ZA 12개: 사람이 표시한 다음 포인트 시작(원본 정보 없음 보완). 같은 공식 사용
            assert nxt is None or mb['next_point_start'] <= nxt; nxt = mb['next_point_start']
        lim = [e + round(POST_S * fps), total]
        if nxt is not None: lim.append(nxt - round(GAP_S * fps))
        e2 = max(e, min(lim))
        out[cid] = {'video': video, 'offset': off, 'a': a, 'e': e, 'e_new': e2, 'fps': fps, 'video_frames': total, 'next_start': nxt,
                    'N': var_count16((e - a) / fps), 'added_seconds': round((e2 - e) / fps, 3),
                    'manual_boundary': cid in MANUAL, 'limited_by': 'next_point' if nxt is not None and e2 == nxt - round(GAP_S * fps) else ('video_end' if e2 == total else 'plus_2s')}
    return out


def main():
    man_p = HERE / 'manifest_postend.json'
    if man_p.exists(): raise FileExistsError(man_p)
    base = json.loads(BASE_MAN.read_text())['clips']; P = plan(); clips = {}; caps = {}
    for cid, p in P.items():
        N = p['N']; xf.var_count = lambda T, N=N: N
        idx, info = xf.var_indices(p['a'], p['e_new'], p['fps'])
        assert len(idx) == N == len(base[cid]['frames']), (cid, len(idx), N, len(base[cid]['frames']))
        cap = caps.setdefault(p['video'], cv2.VideoCapture(p['video'])); d = HERE / 'frames' / cid; d.mkdir(parents=True, exist_ok=True); frames = []
        for k, i in enumerate(idx):
            f, _ = xf.save(cap, i, d / f'f{k:02d}_{i:06d}.png', p['fps'])
            f['source_index'] = int(i - p['offset']); f['time_seconds'] = round((i - p['offset']) / p['fps'], 3)
            f['after_original_end'] = bool(i >= p['e']); frames.append(f)
        src_frames = base[cid]['source_frames'] if p['offset'] == 0 else max(base[cid]['source_frames'], max(x['source_index'] for x in frames) + 1)
        clips[cid] = {'frames': frames, 'source_frames': src_frames, 'source_fps': p['fps'], 'rule': {**info, 'N_from_original_T': N}, 'plan': p,
                      'post_frames': sum(x['after_original_end'] for x in frames)}
        print(cid, N, p['added_seconds'], p['limited_by'], clips[cid]['post_frames'], flush=True)
    man = {'settings': {'doc': __doc__, 'labels_used': False, 'base_manifest_sha256': sha(BASE_MAN.read_bytes()), 'post_seconds': POST_S, 'gap_seconds': GAP_S}, 'clips': clips}
    man_p.write_text(json.dumps(man, ensure_ascii=False, indent=1) + '\n'); print('manifest', sha(man_p.read_bytes()))


if __name__ == '__main__':
    main()
