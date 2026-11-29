"""마지막 모델 입력 프레임 2장에서 전자 판정 'OUT' 표시(상단 광고판·심판석) 보이는지 사람이 보기 위한 몽타주 (읽기만).
출력: sheets/out_display_{1,2}.jpg — 포인트마다 마지막 2장의 상단 띠(y 0–60 + 심판석 영역) 확대"""
import json, cv2, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parent
man = json.loads((E / 'mm-retrain-prep-20261124/results/frame_manifest_variable16.json').read_text())['clips']
view = {json.loads(l)['clip_id']: json.loads(l) for l in (E / 'hier-finish-20261125/data/view_za_split.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()}
ids = sorted(c for c in view if c.startswith('ZA_S2_'))
ab = {'위너': 'WIN', '아웃': 'OUT', '네트 실수': 'NET', '서브 에이스': 'ACE', '서비스 위너': 'SW', '더블폴트': 'DF'}
rows = []
for cid in ids:
    tiles = []
    for f in man[cid]['frames'][-2:]:
        im = cv2.imread(f['file'])
        band = cv2.resize(im[10:70, 120:640], None, fx=1.2, fy=1.2)           # 상단 광고판
        chair = cv2.resize(im[60:200, 510:640], (int(130 * 1.2 * 60 * 1.2 / (140 * 1.2)), int(60 * 1.2)))  # 심판석(높이 맞춤)
        tiles.append(np.hstack([band, chair]))
    t = np.hstack([tiles[0], np.full((tiles[0].shape[0], 6, 3), 255, np.uint8), tiles[1]])
    lab = np.zeros((t.shape[0], 150, 3), np.uint8)
    cv2.putText(lab, cid[-3:], (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(lab, ab[view[cid]['finish_type']], (4, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    rows.append(np.hstack([lab, t]))
for k in range(2):
    part = rows[k * 25:(k + 1) * 25]
    cv2.imwrite(str(H / f'sheets/out_display_{k + 1}.jpg'), np.vstack([np.vstack([r, np.full((3, r.shape[1], 3), 128, np.uint8)]) for r in part]), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(len(ids), rows[0].shape)
