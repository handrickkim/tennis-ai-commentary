"""AF 외부 보조 평가 1회(오프라인, 12-04 사용자 일괄 승인). 웹 서비스와 같은 함수(match_analysis.analyze, infer_server.QwenBackend·commentary)를
수정 없이 호출해 알카프리츠 1–3세트를 자동 분할 → 프레임 추출 → B_s42_e2 실제 추론 → v2 해설(P0)까지 처리한다. 정답 라벨은 읽지 않는다(채점은 CPU 별도).
- 분할 규칙 auto(서비스 기본값). 점수판 신호 없음(웹과 같음). mock 없음.
- 출력: service_1204/af/<S1|S2|S3>/(segments.json, point_results/, timeline.json), af/run_meta.json. 이미 있으면 거부(1회 실행).
usage: af_offline_1204.py"""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import json, sys, time
from pathlib import Path
WEB = Path((_WS + '/tennis-commentary/inference-web-20261201')); sys.path.insert(0, str(WEB)); sys.dont_write_bytecode = True
import infer_server as IS  # noqa: E402
import match_analysis as MA  # noqa: E402
A = Path(__file__).resolve().parents[2]; OUT = A / 'service_1204/af'
ADP = A / 'B/runs/B_s42/adapters/epoch2'
V = WEB.parent / 'match-videos/alcaraz-fritz'
SETS = {'S1': V / '알카프리츠1SET.mp4', 'S2': V / '알카프리츠2SET.mp4', 'S3': V / '알카프리츠3SET.mp4'}
if OUT.exists(): raise SystemExit(f'{OUT} 이미 있음 — 1회 실행 원칙, 덮어쓰지 않음')
OUT.mkdir(parents=True)
B = IS.QwenBackend(ADP); _pred = B.predict; PT = []


def predict(clip, job_id):
    r = _pred(clip, job_id); PT.append({'id': job_id, 'seconds': r.get('seconds'), 'frames': len(clip.get('frames', [])), 'video_tokens': r.get('video_tokens')}); return r


B.predict = predict
meta = {'adapter': str(ADP), 'started': time.strftime('%F %T'), 'sets': {}}
for s, v in SETS.items():
    w = OUT / s; w.mkdir(); st = []; last = [None, -1.0]
    def prog(stage, frac, **kw):
        if stage != last[0] or frac - last[1] >= 0.1 or frac >= 1.0:
            st.append({'t': time.strftime('%T'), 'stage': stage, 'frac': round(frac, 3), **kw}); last[0], last[1] = stage, frac
    t0 = time.time(); n0 = len(PT)
    tl = MA.analyze(v, w, B, IS.commentary, prog, 'auto', True)
    meta['sets'][s] = {'video': str(v), 'wall_seconds': round(time.time() - t0, 1), 'stages': st, 'counts': tl['counts'], 'segmenter': tl['segmenter'], 'mock': tl['mock'],
                       'predict_seconds': [p['seconds'] for p in PT[n0:]]}
    print(s, json.dumps({k: meta['sets'][s][k] for k in ('wall_seconds', 'counts', 'segmenter', 'mock')}, ensure_ascii=False), flush=True)
import torch  # noqa: E402
meta.update(finished=time.strftime('%F %T'), model_load_seconds=getattr(B, 'load_seconds', None), peak_reserved_gib=round(torch.cuda.max_memory_reserved(0) / 2 ** 30, 2), predicts=PT)
(OUT / 'run_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
bad = [s for s, m in meta['sets'].items() if m['mock'] or m['counts']['failed'] or not m['counts']['analyzed']]
print('AF_RUN_OK' if not bad else f'AF_RUN_FAIL {bad}'); sys.exit(0 if not bad else 1)
