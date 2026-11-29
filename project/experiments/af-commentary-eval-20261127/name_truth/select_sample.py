"""이름 정답 육안 검증 표본 30 — 세트별 비례(S1 12 · S2 11 · S3 7), random.Random(20261127).sample, 평가 ID 정렬 순서에서.
라벨·예측·이름 매핑 결과를 읽지 않는다(구간 시작 시각만). 이미지: 포인트 시작+0.5초 점수판 확대 + 같은 시각·+1.5초 전체 화면(서버 위치 확인용)."""
import json, random, sys, tempfile
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; EXP = HERE.parents[1]; AF = EXP / 'af-independent-eval-20261125'
sys.path.insert(0, str(EXP.parent / 'semiauto-commentary'))
from af_label_store import AFLabelStore
N = {'S1': 12, 'S2': 11, 'S3': 7}; SEED = 20261127


def points():
    fr = json.loads((AF / 'labels/freeze-20261126-052014.json').read_text())
    with tempfile.TemporaryDirectory() as t:   # 라벨 CSV 미사용(없는 경로)
        st = AFLabelStore(AF, labels_path=Path(t) / 'none.csv', state_dir=Path(t), segments_path=AF / fr['segments_af_json']['path'], points_file=AF / fr['base_points']['path'])
        P = {p: dict(st.points[p]) for p in st.order}
    return fr['eval_point_ids'], P


def frame_at(path, t, seq_cache={}):
    cap = cv2.VideoCapture(str(path)); best = None
    if 'S1' in str(path) or '1SET' in str(path):   # S1 가변 프레임률: 순차 디코딩 + PTS
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, (t - 3) * 1000))
        while cap.grab():
            tt = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if tt >= t - 1e-3: ok, best = cap.retrieve(); break
    else:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, best = cap.read()
    return best


def main():
    ids, P = points(); cfg = json.loads((HERE.parent / 'config/af_match.json').read_text()); rng = random.Random(SEED); sel = []
    for s in ('S1', 'S2', 'S3'):
        pool = sorted(i for i in ids if P[i]['set_key'] == s); sel += sorted(rng.sample(pool, N[s]))
    (HERE / 'sample.json').write_text(json.dumps({'rule': __doc__, 'seed': SEED, 'per_set': N, 'point_ids': sel}, ensure_ascii=False, indent=1) + '\n')
    img = HERE / 'images'; img.mkdir(exist_ok=True)
    for pid in sel:
        p = P[pid]; v = cfg['videos'][p['set_key']]; a = p['start_seconds']; tiles = []
        for dt in (0.5, 1.5):
            f = frame_at(v, a + dt); h, w = f.shape[:2]
            sb = cv2.resize(f[int(.80 * h):int(.98 * h), int(.02 * w):int(.32 * w)], (560, int(560 * .18 * h / (.30 * w))), interpolation=cv2.INTER_CUBIC)
            full = cv2.resize(f, (560, int(560 * h / w)))
            bar = np.full((26, 560, 3), 30, np.uint8); cv2.putText(bar, f'{pid} start+{dt}s (t={a + dt:.2f})', (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            tiles.append(np.concatenate([bar, full, sb], 0))
        cv2.imwrite(str(img / f'{pid}.png'), np.concatenate(tiles, 1))
    print(sel)


if __name__ == '__main__':
    main()
