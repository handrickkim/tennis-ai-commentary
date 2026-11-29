"""사람 검수(labels_human.csv) 후 진단 — 고정된 탐지기(MAD A/B, 오디오 C1/C2)와 규칙·임계값은 바꾸지 않는다.

읽기만 하는 입력: ../lastshot-feasibility-20261124/{labels_human.csv, results/auto_estimates.json, results/motion_*.npz,
                  audio-20261124/results/audio_estimates.json}, ../mm-retrain-prep-20261124/results/frame_manifest_variable16.json
출력: results/diagnostics.json (이 폴더에만 씀)

1) 주 평가: '확실' 18행 (평가 스크립트 결과와 같은 수치를 다시 계산해 대조)
2) 민감도: ZA_S2_P05 제외(필드는 '확실'이지만 메모에 '불확실로 기록함' — 라벨은 고치지 않음)
3) 참고: 불확실 6행은 1프레임 후보 범위(a-b)의 a를 접촉 직전 프레임으로 보고 별도 표시(주 평가에 섞지 않음)
4) 기준선: '방송 컷 시각 e' 자체를 마지막 타구로 보는 무정보 추정 (라벨로 조정하지 않음)
5) 실패 원인: 정답 ±0.2초 안에 고정 규칙의 후보(오디오 피크, MAD 스윙 피크)가 있었는지, 정답 뒤 컷까지 후보가 몇 개였는지
6) variable16: 실제 학습에 쓴 프레임(source_index)과 접촉 프레임의 최근접 거리
"""
import csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LS = HERE.parent / 'lastshot-feasibility-20261124'
sys.path.insert(0, str(LS))
from lastshot import rolling  # 고정 규칙의 보조 함수 그대로 사용

CK, HK = 'certainty(확실/불확실/판단불가)', 'hitter_side(위쪽/아래쪽)'
labels = list(csv.DictReader(open(LS / 'labels_human.csv', encoding='utf-8-sig')))
mad = {p['point_id']: p for p in json.loads((LS / 'results/auto_estimates.json').read_text())['points']}
finish = json.loads((LS / 'results/auto_estimates.json').read_text())['selection_finish']
aud = {p['point_id']: p for p in json.loads((LS / 'audio-20261124/results/audio_estimates.json').read_text())['points']}
v16 = json.loads((HERE.parent / 'mm-retrain-prep-20261124/results/frame_manifest_variable16.json').read_text())['clips']


def mad_candidates(pid):
    """lastshot.estimate 와 같은 규칙(z≥4 국소최대, 활동 끝 이전)으로 후보 목록만 다시 꺼낸다."""
    p = mad[pid]; z_ = np.load(LS / f'results/motion_{pid}.npz'); fps = p['fps']; a = p['window'][0]
    sig = {'위쪽': z_['top'] / max(np.median(z_['top']), 1e-6), '아래쪽': z_['bottom'] / max(np.median(z_['bottom']), 1e-6)}
    both = rolling(np.maximum(sig['위쪽'], sig['아래쪽']), int(0.5 * fps), np.mean)
    act = np.nonzero(both >= 1.0)[0]; end_i = int(act[-1]) if len(act) else len(both) - 1
    out = []
    for side, s in sig.items():
        r = s - rolling(s, int(fps), np.median); m = 1.4826 * np.median(np.abs(r - np.median(r))) or 1e-6; z = r / m
        loc = rolling(z, int(0.5 * fps), np.max)
        out += [((a + i) / fps, side) for i in range(len(z)) if z[i] >= 4 and z[i] == loc[i] and i <= end_i]
    chk = max(out, key=lambda c: c[0]) if out else None
    assert chk is None or abs(chk[0] - p['A_time_s']) < 1e-3, f'{pid}: MAD 후보 재현 실패'
    return sorted(out)


rows = []
for l in labels:
    pid = l['point_id']; p = mad[pid]; q = aud[pid]; fps = p['fps']; e = p['window'][1] / fps
    cert = l[CK].strip()
    if l['last_shot_frame'].strip():
        f = int(l['last_shot_frame'])
    else:
        a_, b_ = map(int, l['candidate_frames(불확실 시 후보 범위)'].split('-')); f = a_
    t = f / fps
    ac = [c[0] for c in q['candidates']]; mc = mad_candidates(pid)
    src = [fr['source_index'] for fr in v16[pid]['frames']]
    near = min(src, key=lambda s: abs(s - f))
    after = [s for s in src if s >= f]
    rows.append({
        'point_id': pid, 'certainty': cert, 'finish': finish[pid], 'hitter': l[HK], 'label_frame': f, 'label_t': round(t, 3),
        'cut_minus_label_s': round(e - t, 3),
        'err_s': {'C1': round(q['C1_time_s'] - t, 3), 'C2': round(q['C2_time_s'] - t, 3),
                  'MAD_A': round(p['A_time_s'] - t, 3), 'MAD_B': round(p['B_time_s'] - t, 3), 'cut_e': round(e - t, 3)},
        'MAD_A_side_ok': p['A_side'] == l[HK] if l[HK] else None,
        'audio_nearest_cand_s': round(min((c - t for c in ac), key=abs), 3) if ac else None,
        'audio_cands_after_label_to_cut': sum(t + 0.2 < c < e for c in ac),
        'audio_cands_after_times_rel_s': [round(c - t, 2) for c in ac if t + 0.2 < c < e],
        'mad_nearest_cand_s': round(min((c[0] - t for c in mc), key=abs), 3) if mc else None,
        'mad_cands_after_label_to_cut': sum(t + 0.2 < c[0] < e for c in mc),
        'v16_n': len(src), 'v16_nearest_frame_diff': near - f, 'v16_step_frames_tail': int(np.median(np.diff(src[-6:]))),
        'v16_has_frame_within_3f': abs(near - f) <= 3, 'v16_has_frame_within_6f': abs(near - f) <= 6,
        'v16_frames_after_contact': len(after), 'v16_last_frame_minus_label': src[-1] - f,
    })


def stat(rs, k):
    v = np.array([abs(r['err_s'][k]) for r in rs]); s = np.array([r['err_s'][k] for r in rs])
    return {'n': len(rs), 'median_abs_s': round(float(np.median(v)), 3), 'mean_abs_s': round(float(v.mean()), 3),
            'within_0.2s': int((v <= 0.2).sum()), 'within_0.5s': int((v <= 0.5).sum()), 'within_1.0s': int((v <= 1.0).sum()),
            'missing': 0, 'late_gt_0.5s': int((s > 0.5).sum()), 'early_gt_0.5s': int((s < -0.5).sum()),
            'signed_median_s': round(float(np.median(s)), 3)}


def summary(rs):
    out = {k: stat(rs, k) for k in ('MAD_A', 'MAD_B', 'C1', 'C2', 'cut_e')}
    out['audio_cand_within_0.2s'] = sum(r['audio_nearest_cand_s'] is not None and abs(r['audio_nearest_cand_s']) <= 0.2 for r in rs)
    out['mad_cand_within_0.2s'] = sum(r['mad_nearest_cand_s'] is not None and abs(r['mad_nearest_cand_s']) <= 0.2 for r in rs)
    out['audio_cands_after_label_median'] = float(np.median([r['audio_cands_after_label_to_cut'] for r in rs]))
    out['mad_cands_after_label_median'] = float(np.median([r['mad_cands_after_label_to_cut'] for r in rs]))
    out['MAD_A_side_ok'] = f"{sum(bool(r['MAD_A_side_ok']) for r in rs)}/{sum(r['MAD_A_side_ok'] is not None for r in rs)}"
    out['v16_within_3f(0.1s)'] = sum(r['v16_has_frame_within_3f'] for r in rs)
    out['v16_within_6f(0.2s)'] = sum(r['v16_has_frame_within_6f'] for r in rs)
    out['v16_abs_nearest_median_f'] = float(np.median([abs(r['v16_nearest_frame_diff']) for r in rs]))
    out['v16_frames_after_contact_median'] = float(np.median([r['v16_frames_after_contact'] for r in rs]))
    out['v16_zero_frames_after_contact'] = sum(r['v16_frames_after_contact'] == 0 for r in rs)
    out['cut_minus_label'] = {'median': float(np.median([r['cut_minus_label_s'] for r in rs])),
                              'min': min(r['cut_minus_label_s'] for r in rs), 'max': max(r['cut_minus_label_s'] for r in rs)}
    return out


certain = [r for r in rows if r['certainty'] == '확실']
res = {'note': '고정 탐지기·임계값 변경 없음. 주 평가는 확실 행만. 민감도·참고 결과는 주 평가와 섞지 않음',
       'counts': {k: sum(r['certainty'] == k for r in rows) for k in ('확실', '불확실', '판단불가')},
       'labels_sha256': __import__('hashlib').sha256((LS / 'labels_human.csv').read_bytes()).hexdigest(),
       'primary_certain': summary(certain),
       'reference_uncertain_candidate_start': summary([r for r in rows if r['certainty'] == '불확실']),
       'by_finish_certain': {f: {k: stat([r for r in certain if r['finish'] == f], k)['median_abs_s'] for k in ('MAD_A', 'C1', 'C2', 'cut_e')} | {'n': sum(r['finish'] == f for r in certain)}
                             for f in sorted({r['finish'] for r in certain})},
       'rows': rows}
(HERE / 'results').mkdir(exist_ok=True)
(HERE / 'results/diagnostics.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, ensure_ascii=False, indent=1))
for r in rows:
    print(r['point_id'], r['certainty'], r['finish'], 'cut-lab', r['cut_minus_label_s'], 'err', r['err_s'], '| aud near', r['audio_nearest_cand_s'],
          'after', r['audio_cands_after_times_rel_s'], '| mad near', r['mad_nearest_cand_s'], 'after', r['mad_cands_after_label_to_cut'],
          '| v16 near', r['v16_nearest_frame_diff'], 'step', r['v16_step_frames_tail'], 'after', r['v16_frames_after_contact'])
