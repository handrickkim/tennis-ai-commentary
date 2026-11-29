"""오분류 대표 포인트의 '모델이 실제로 본 프레임' 검사용 시트 (읽기만, GPU 없음).
 - sheets/<id>_all16.jpg : variable16 16장(모델 입력 PNG 그대로, 640×352 → 절반 축소) 4×4, 프레임 번호·경기 시작 기준 시각
 - sheets/<id>_tail.jpg  : 마지막 4장 원래 크기(640×352) + (사람 검수 라벨이 있으면) 종료 이벤트 프레임을 원본에서 같은 크기로 읽은 것
원본 영상·프레임은 읽기만 한다.
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
MAN = json.loads((EXP / 'mm-retrain-prep-20261124/results/frame_manifest_variable16.json').read_text())['clips']
VIEW = {json.loads(l)['clip_id']: json.loads(l) for l in (EXP / 'hier-finish-20261125/data/view_za_split.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()}
LS = {r['point_id']: r for r in csv.DictReader(open(EXP / 'lastshot-feasibility-20261124/labels_human.csv', encoding='utf-8-sig'))}
EE = 'end_event_frame(착지·네트·위너 통과)'
POINTS = sys.argv[1:] or ['ZA_S2_P36', 'ZA_S2_P44', 'ZA_S2_P05', 'ZA_S2_P40', 'ZA_S2_P09', 'ZA_S2_P31', 'ZA_S2_P49',
                          'ZA_S2_P12', 'ZA_S2_P30', 'ZA_S2_P38', 'ZA_S2_P43', 'ZA_S2_P11']


def label(img, text, color=(255, 255, 255)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def main():
    out = HERE / 'sheets'; out.mkdir(exist_ok=True)
    idx_md = ['# 검사 시트 (모델 입력 프레임)', '', '| 포인트 | 정답 | 길이 | 타구 수 | 마지막 타구(사람) | 종료 이벤트(사람) |', '|---|---|---|---|---|---|']
    for cid in POINTS:
        v = VIEW[cid]; a, e = v['window']; fps = v['source_fps']; fr = MAN[cid]['frames']
        h = LS.get(cid, {}); lsf = int(h['last_shot_frame']) if h.get('last_shot_frame') else None; eef = int(h[EE]) if h.get(EE) else None
        tiles = []
        for k, f in enumerate(fr):
            im = cv2.imread(f['file']); i = f['source_index']
            tag = ''
            if lsf is not None and abs(i - lsf) <= 3: tag += ' ~LAST'
            if eef is not None and abs(i - eef) <= 3: tag += ' ~END'
            tiles.append(label(cv2.resize(im, (320, 176), interpolation=cv2.INTER_AREA), f'f{k:02d} {(i - a) / fps:5.2f}s{tag}', (0, 255, 255) if tag else (255, 255, 255)))
        while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)])
        cv2.imwrite(str(out / f'{cid}_all16.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
        tail = [label(cv2.imread(f['file']), f"model f{len(fr) - 4 + k:02d}  {(f['source_index'] - a) / fps:5.2f}s") for k, f in enumerate(fr[-4:])]
        extra = []
        cap = cv2.VideoCapture(v['video_path'])
        for name, fi in (('human LAST', lsf), ('human END', eef)):
            if fi is None: continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, im = cap.read()
            if ok: extra.append(label(cv2.resize(im, (640, 352), interpolation=cv2.INTER_AREA), f'{name} (not in model input)  {(fi - a) / fps:5.2f}s', (0, 255, 0)))
        cap.release()
        tiles = tail + extra
        while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f'{cid}_tail.jpg'), np.vstack([np.hstack(tiles[r:r + 2]) for r in range(0, len(tiles), 2)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        idx_md.append(f"| {cid} | {v['finish_type']} | {(e - a) / fps:.2f}s | {v.get('shot_count')} | {'' if lsf is None else f'{(lsf - a) / fps:.2f}s'} | {'' if eef is None else f'{(eef - a) / fps:.2f}s'} |")
        print(cid, 'ok')
    (out / 'index.md').write_text('\n'.join(idx_md) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
