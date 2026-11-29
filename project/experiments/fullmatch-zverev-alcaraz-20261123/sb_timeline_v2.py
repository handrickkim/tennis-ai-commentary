"""2세트 점수판 시간축 재판독 (v1 이 3칸 점수판에서 1세트 점수를 게임 수로 읽는 문제).
같은 프레임(results/sb_timeline.json 의 frame)을 PROMPT_V2 + 형식 파싱(scoreboard_crosscheck.parse_fmt, set_02 = 3칸)으로 다시 읽는다.
1세트는 v1 결과 유지. 출력: results/sb_timeline_v2_set02.json (기존 sb_timeline.json 은 보존)
"""
import json, sys
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from scoreboard_crosscheck import sb, ft, PROMPT_V2, parse_fmt  # noqa: E402
out_p = ROOT / 'results/sb_timeline_v2_set02.json'
if out_p.exists():
    raise FileExistsError('기존 결과 보존')
tl = json.loads((ROOT / 'results/sb_timeline.json').read_text())['points']
pts = {p['point_id']: p for p in json.loads((ROOT / 'results/points.json').read_text())['points']}
processor = ft.load_processor(); model = ft.load_base(training=False); model.eval()
res = {'reader': 'Qwen3-VL-4B base + PROMPT_V2 + parse_fmt(ncols=3)', 'points': {}}; cap = None
for pid, reads in tl.items():
    if pts[pid]['set_id'] != 'set_02':
        continue
    cap = cap or cv2.VideoCapture(pts[pid]['video_path']); new = []
    for r in reads:
        cap.set(cv2.CAP_PROP_POS_FRAMES, r['frame']); ok, f = cap.read()
        raw = sb.ask(model, processor, sb.crop(f), PROMPT_V2, ft.generate, max_new_tokens=96); p = parse_fmt(raw, 3)
        new.append({**{k: r[k] for k in ('frame', 't', 'phase')}, 'state': p['state'] if p else None, 'raw': raw})
    res['points'][pid] = new
    print(pid, [x['state'] for x in new][:2], '...', new[-1]['state'], flush=True)
out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=list) + '\n')
