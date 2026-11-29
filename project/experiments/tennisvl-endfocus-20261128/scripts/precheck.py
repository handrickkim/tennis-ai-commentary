"""학습 전 검증(학습 세트 3,113만 사용; 검증 340 미사용). 라벨/원시 타구 시각은 '규칙 점검'에만 사용하고 규칙·모델 입력에는 쓰지 않음.
출력: results/precheck.json, results/precheck_time_hist.png, results/precheck_contact_*.jpg"""
import json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent; R1 = ROOT.parent / 'tennisvl-qlora-20261128'; INT = ROOT.parent / 'tennisvl-integration-20261127'
r1 = json.loads((R1 / 'data/frame_manifest.json').read_text())['clips']; ef = json.loads((ROOT / 'data/frame_manifest.json').read_text())['clips']
raw = {json.loads(l)['video'].split('/')[-1][:-4]: json.loads(l)['meta'] for l in open(INT / 'meta/rallies_train.jsonl')}
rows = [json.loads(l) for l in open(ROOT / 'data/train.jsonl')]
def bucket(n): return '1' if n == 1 else '2' if n == 2 else '3-4' if n <= 4 else '5-8' if n <= 8 else '9+'
rel = {'r1': [], 'ef': []}; G = defaultdict(lambda: defaultdict(list)); out = {}
for r in rows:
    c = r['clip_id']; m = raw[c]; fps = r1[c]['source_fps']; a = int(re.findall(r'_(\d+)_(\d+)$', c)[0][0]); t0 = a / fps
    hits = [h['hit_timestamp_second'] - t0 for h in m['rally']]; lh = hits[-1]; T = r1[c]['source_frames'] / fps
    grp = {'pw': '서버 득점' if r['target']['point_winner'] == r['target']['server'] else '리시버 득점', 'tour': r['match_id'].split('-')[2],
           'len': bucket(r['target']['shot_count']), 'T>5': T > 5}
    for k, man in (('r1', r1), ('ef', ef)):
        ts = np.array([f['time_seconds'] for f in man[c]['frames']])
        d = ts - lh; rel[k] += d.tolist()
        stats = {'n_after_last_hit_plus3s': int((d > 3).sum()), 'n_in_last_hit_-2_to_+1.5': int(((d >= -2) & (d <= 1.5)).sum()),
                 'gap_to_last_hit': float(np.abs(d).min()), 'n_frames_covering_last2_shots': int((ts >= (hits[-2] if len(hits) > 1 else 0) - 0.3).sum())}
        for gk, gv in grp.items():
            for sk, sv in stats.items(): G[f'{gk}={gv}'][f'{k}:{sk}'].append(sv)
        for sk, sv in stats.items(): G['ALL'][f'{k}:{sk}'].append(sv)
out['by_group_mean'] = {g: {k: round(float(np.mean(v)), 3) for k, v in d.items()} | {'n': len(next(iter(d.values()))) // 1} for g, d in G.items()}
out['frames_identical_count'] = all(len(r1[c]['frames']) == len(ef[c]['frames']) for c in ef)
from PIL import Image
out['frame_sizes_identical'] = all(Image.open(r1[c]['frames'][0]['file']).size == Image.open(ef[c]['frames'][0]['file']).size for c in list(ef)[::50])
(ROOT / 'results').mkdir(exist_ok=True); (ROOT / 'results/precheck.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
plt.figure(figsize=(9, 4)); bins = np.arange(-20, 6, 0.5)
for k, lab in (('r1', 'r1 (variable16)'), ('ef', 'end-focused')): plt.hist(rel[k], bins=bins, histtype='step', lw=2, label=lab)
plt.axvline(0, color='k', ls='--'); plt.xlabel('frame time − last hit time (s)  [train 3,113]'); plt.ylabel('frames'); plt.legend(); plt.tight_layout()
plt.rcParams['font.family'] = 'DejaVu Sans'; plt.savefig(ROOT / 'results/precheck_time_hist.png', dpi=110)
# contact sheets: 학습 클립 6개(길이 층화, 고정 시드)
rng = np.random.default_rng(42); long_ = [r for r in rows if r1[r['clip_id']]['source_frames'] / r1[r['clip_id']]['source_fps'] > 5]
pick = []
for lo, hi in ((5, 8), (8, 12), (12, 18), (18, 99)):
    cand = [r for r in long_ if lo < r1[r['clip_id']]['source_frames'] / r1[r['clip_id']]['source_fps'] <= hi]; pick.append(cand[rng.integers(len(cand))])
pick += [long_[i] for i in rng.integers(len(long_), size=2)]
for j, r in enumerate(pick):
    c = r['clip_id']; rowsimg = []
    for man in (r1, ef):
        ims = [cv2.resize(cv2.imread(f['file']), (160, 90)) for f in man[c]['frames']]
        for im, f in zip(ims, man[c]['frames']): cv2.putText(im, f"{f['time_seconds']:.1f}s", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        ims += [np.zeros_like(ims[0])] * (16 - len(ims)); rowsimg.append(np.hstack(ims))
    lh = raw[c]['rally'][-1]['hit_timestamp_second'] - int(re.findall(r'_(\d+)_(\d+)$', c)[0][0]) / r1[c]['source_fps']
    hdr = np.zeros((22, rowsimg[0].shape[1], 3), np.uint8); cv2.putText(hdr, f'{c[:70]}  T={r1[c]["source_frames"]/r1[c]["source_fps"]:.1f}s last_hit={lh:.1f}s  top=r1  bottom=end-focused', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(str(ROOT / f'results/precheck_contact_{j}.jpg'), np.vstack([hdr] + rowsimg), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(json.dumps(out, ensure_ascii=False, indent=1))
