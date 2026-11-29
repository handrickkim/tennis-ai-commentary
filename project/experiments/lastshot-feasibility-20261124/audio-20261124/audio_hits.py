"""오디오 기반 라켓 타격음 후보·마지막 타구 시점 추정 (Python 표준 라이브러리 wave + NumPy 만, GPU·학습 없음). 개발용.

규칙은 실행 전에 RULES 로 고정한다. 라벨·점수판·종료 방식은 탐지에 쓰지 않는다. 사람 검수 정답(labels_human.csv)이 없으면
--evaluate 는 실행을 거부한다(정답을 추측·생성하지 않음). 결과를 보고 임계값을 바꾸지 않는다.

  --detect   : wav/set_0{1,2}.wav (ffmpeg 로 원본 MP4 에서 16kHz 모노 추출) → ZA 포인트별 타격음 후보, C1/C2 추정
               → results/audio_estimates.json (+ sha256). 기존 MAD A/B 추정과 나란히 비교표(정답 없음)도 기록
  --evaluate --labels <csv> : '확실' 행만으로 C1·C2·A·B 오차(중앙값, 0.2/0.5초 이내), 누락·오탐 사례
"""
from __future__ import annotations
import argparse, csv, hashlib, json, wave
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LS = HERE.parent
PROJECT = LS.parents[1]
POINTS = PROJECT / 'experiments/fullmatch-zverev-alcaraz-20261123/results/points_final.json'
VIEW = PROJECT / 'experiments/mm-retrain-prep-20261124/data/mm_events_v3_view.jsonl'
SR, NFFT, HOP = 16000, 512, 160
RULES = {
    'audio': 'ffmpeg(imageio-ffmpeg 0.8.1 번들, 실험 폴더 tools/ 에만 설치) 로 원본 MP4 오디오 → 16kHz 모노 PCM WAV. 원본 변경 없음',
    'av_offset_s': 0.0,
    'onset': f'STFT(Hann {NFFT} 샘플=32ms, hop {HOP}=10ms) 로그 크기(log1p)의 양의 차이 합(spectral flux), 대역 1.5–6 kHz',
    'normalize': '포인트 경기 구간 [a, e) 의 onset 중앙값·MAD 로 z = (x − median) / (1.4826·MAD)',
    'peaks': 'z ≥ 5 이고 ±0.1초 안 최댓값, 후보끼리 0.25초 미만이면 큰 쪽만',
    'C1_last_onset': '경기 구간 [a, e) 안 마지막 후보',
    'C2_rally_chain': '구간 시작 3초 안 첫 후보(서브)에서 출발해, 직전 타구 뒤 0.5–2.5초 안의 첫 후보를 다음 타구로 잇고, 더 없으면 그 마지막을 마지막 타구로',
    'scope': 'ZA 검수 확정 80포인트 전부 추정(검수 표본 24개 포함). 정답 비교는 사람 검수 24개만',
    'no_label_use': '탐지에 라벨·점수판·종료 방식 사용 안 함. 타구 수 비교는 고정 후 진단용으로만',
}


def sha(b): return hashlib.sha256(b).hexdigest()


def load_wav(p):
    with wave.open(str(p)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float32) / 32768.0


def onset_env(x):
    win = np.hanning(NFFT).astype(np.float32); n = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    freqs = np.fft.rfftfreq(NFFT, 1 / SR); band = (freqs >= 1500) & (freqs <= 6000)
    out = np.empty(n, np.float32); prev = None
    for s in range(0, n, 4096):                       # 메모리 절약용 분할
        mag = np.log1p(np.abs(np.fft.rfft(x[idx[s:s + 4096]] * win, axis=1))[:, band])
        if prev is not None: mag = np.vstack([prev, mag])
        d = np.maximum(np.diff(mag, axis=0), 0).sum(1)
        if prev is None: d = np.concatenate([[0], d])
        out[s:s + len(d)] = d
        prev = mag[-1:]
    return out                                         # out[k] = 프레임 k 시작 시각 k*HOP/SR 의 onset


def detect_point(env, a_s, e_s):
    t = np.arange(len(env)) * HOP / SR + NFFT / 2 / SR   # 창 중심 시각
    m = (t >= a_s) & (t < e_s); seg = env[m]; ts = t[m]
    med = np.median(seg); mad = 1.4826 * np.median(np.abs(seg - med)) or 1e-6; z = (seg - med) / mad
    w = int(0.1 * SR / HOP); cands = []
    for i in range(len(z)):
        if z[i] >= 5 and z[i] == z[max(0, i - w):i + w + 1].max():
            cands.append((float(ts[i]), float(z[i])))
    keep = []
    for c in cands:
        if keep and c[0] - keep[-1][0] < 0.25:
            if c[1] > keep[-1][1]: keep[-1] = c
        else:
            keep.append(c)
    c1 = keep[-1][0] if keep else None
    chain = []
    first = [c for c in keep if c[0] <= a_s + 3.0]
    if first:
        chain = [first[0]]
        while True:
            nxt = next((c for c in keep if 0.5 <= c[0] - chain[-1][0] <= 2.5), None)
            if nxt is None: break
            chain.append(nxt)
    return {'candidates': [[round(c[0], 3), round(c[1], 1)] for c in keep], 'C1_time_s': None if c1 is None else round(c1, 3),
            'C2_time_s': round(chain[-1][0], 3) if chain else None, 'C2_chain_len': len(chain)}


def detect():
    out = HERE / 'results/audio_estimates.json'
    if out.exists(): raise SystemExit('이미 고정됨 — 덮어쓰지 않음')
    pts = {p['point_id']: p for p in json.loads(POINTS.read_text())['points']}
    za = [json.loads(l) for l in VIEW.read_text().splitlines() if l.strip()]
    za = sorted(r['clip_id'] for r in za if r['session_id'] == 'zverev_alcaraz_match_01')
    wavs = {s: HERE / f'wav/{s}.wav' for s in ('set_01', 'set_02')}
    env = {s: onset_env(load_wav(p)) for s, p in wavs.items()}
    mad = {q['point_id']: q for q in json.loads((LS / 'results/auto_estimates.json').read_text())['points']}
    res = {'rules': RULES, 'wav_sha256': {s: sha(p.read_bytes()) for s, p in wavs.items()}, 'points': []}
    for pid in za:
        p = pts[pid]; a, e = p['window']; fps = p['source_fps']
        d = detect_point(env[p['set_id']], a / fps + RULES['av_offset_s'], e / fps + RULES['av_offset_s'])
        rec = {'point_id': pid, 'set_id': p['set_id'], 'window': [a, e], 'fps': fps, 'cut_s': round(e / fps, 3), 'in_review_sample': pid in mad, **d}
        if pid in mad: rec['MAD_A_time_s'] = mad[pid]['A_time_s']; rec['MAD_B_time_s'] = mad[pid]['B_time_s']
        res['points'].append(rec)
    (HERE / 'results').mkdir(exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1)); (HERE / 'results/audio_estimates.sha256').write_text(sha(out.read_bytes()) + '\n')
    S = [r for r in res['points'] if r['in_review_sample']]
    print('points', len(res['points']), 'review sample', len(S))
    for r in S:
        f = lambda v: '—' if v is None else f"e-{r['cut_s'] - v:.2f}"
        print(f"{r['point_id']}  C1 {f(r['C1_time_s'])}  C2 {f(r['C2_time_s'])} (chain {r['C2_chain_len']})  A {f(r['MAD_A_time_s'])}  B {f(r['MAD_B_time_s'])}  cands {len(r['candidates'])}")


def evaluate(labels):
    p = HERE / 'results/audio_estimates.json'
    if not Path(labels).exists(): raise SystemExit(f'사람 검수 파일 없음: {labels} — 정확도 계산 안 함')
    assert sha(p.read_bytes()) == (HERE / 'results/audio_estimates.sha256').read_text().strip(), '오디오 추정 변경됨'
    E = {r['point_id']: r for r in json.loads(p.read_text())['points']}
    ck = 'certainty(확실/불확실/판단불가)'
    rows = [r for r in csv.DictReader(open(labels, encoding='utf-8-sig')) if r['last_shot_frame'].strip() and r.get(ck, '').strip() == '확실']
    det = []
    for l in rows:
        q = E[l['point_id']]; t = int(l['last_shot_frame']) / q['fps']
        det.append({'point_id': l['point_id'], 'label_t': round(t, 3),
                    **{k: None if q.get(k + '_time_s') is None else round(q[k + '_time_s'] - t, 3) for k in ('C1', 'C2', 'MAD_A', 'MAD_B')}})
    def stat(k):
        v = [abs(r[k]) for r in det if r[k] is not None]; miss = sum(r[k] is None for r in det)
        return {'n': len(det), 'missing_estimate': miss, 'median_abs_s': round(float(np.median(v)), 3) if v else None,
                'within_0.2s': sum(x <= 0.2 for x in v), 'within_0.5s': sum(x <= 0.5 for x in v),
                'late_gt_0.5s': sum(r[k] is not None and r[k] > 0.5 for r in det), 'early_gt_0.5s': sum(r[k] is not None and r[k] < -0.5 for r in det)}
    res = {'labels': str(labels), 'n_certain': len(det), **{k: stat(k) for k in ('C1', 'C2', 'MAD_A', 'MAD_B')}, 'rows': det}
    (HERE / f'results/eval_{Path(labels).stem}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--detect', action='store_true'); ap.add_argument('--evaluate', action='store_true')
    ap.add_argument('--labels', default=str(LS / 'labels_human.csv')); a = ap.parse_args()
    detect() if a.detect else evaluate(a.labels)
