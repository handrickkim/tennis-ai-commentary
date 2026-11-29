"""포인트 경계 검증용 점수판 시간축 (기존 scoreboard.crop/read_crop/parse_reading 재사용, 기본 모델·어댑터 없음).
각 포인트 후보의 경기 구간 + 종료 후 구간에서 1초 간격(+ 구간 시작 0.3초, 구간 끝 직전, 종료 후 끝 직전) 판독.
용도: (1) 한 구간 안에 여러 포인트가 섞였는지(점프 컷) 검증 (2) 후보 간 점수 연속성(하이라이트 생략·리플레이) 검증
     (3) 이후 득점 선수 교차 검증. 모델 예측 단계에는 입력하지 않는다.
출력: results/sb_timeline.json
"""
import json, sys, time
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parent; PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-varframes-scoreboard-20261122'))
sys.path.insert(0, str(PROJECT / 'experiments/finetune-20261121-d9de859ba5'))
import scoreboard as sb  # noqa
import common as ft  # noqa
out_p = ROOT / 'results/sb_timeline.json'
if out_p.exists():
    raise FileExistsError('기존 결과 보존')
pts = json.loads((ROOT / 'results/points.json').read_text())['points']
processor = ft.load_processor(); model = ft.load_base(training=False); model.eval()
res = {'reader': 'Qwen3-VL-4B base, scoreboard.PROMPT (v1)', 'crop': sb.CROP, 'points': {}}
caps = {}; t0 = time.time()
for p in pts:
    cap = caps.setdefault(p['video_path'], cv2.VideoCapture(p['video_path'])); fps = p['source_fps']
    a, e = p['window']; pe = p['post'][1]
    idx = sorted(set([a + 9] + list(range(a + 30, e - 3, 30)) + [e - 3] + list(range(e + 15, pe - 1, 30)) + ([pe - 1] if pe > e else [])))
    reads = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read()
        raw = sb.read_crop(model, processor, sb.crop(f), ft.generate); r = sb.parse_reading(raw)
        reads.append({'frame': i, 't': round(i / fps, 2), 'phase': 'play' if i < e else 'post', 'state': r['state'] if r else None,
                      'names': r['names'] if r else None, 'raw': raw})
    res['points'][p['point_id']] = reads
    print(p['point_id'], round(time.time() - t0), 's', [(x['t'], x['state']) for x in reads if x['phase'] == 'play'][:1],
          '...', [(x['t'], x['state']) for x in reads][-1], flush=True)
out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=list) + '\n')
