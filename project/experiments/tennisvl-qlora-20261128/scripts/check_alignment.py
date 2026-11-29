"""영상–라벨 시간 정렬·누락 검사 → results/alignment_check.json
클립 파일명 <...>_<시작프레임>_<끝프레임>.mp4, JSON 타구 시각 = 원본 경기 기준 초.
검사: (1) 클립·프레임 누락 (2) 클립 프레임 수 ≈ 끝−시작(±2) (3) 모든 타구 시각이 클립 안
(4) 마지막 추출 프레임 시각 ≥ 마지막 타구 시각(끝 장면이 입력에 포함) (5) 프레임 수 = variable16 규칙"""
import json, re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; INT = ROOT.parent / 'tennisvl-integration-20261127'


def main():
    man = json.loads((ROOT / 'data/frame_manifest.json').read_text())['clips']
    raw = {}
    for sp in ('train', 'test'):
        for l in open(INT / f'meta/rallies_{sp}.jsonl'):
            r = json.loads(l); raw[Path(r['video']).stem] = r['meta']
    res = {}; bad = []
    for sp in ('train', 'val', 'test'):
        C = Counter(); tail_gap = []; lead = []
        for l in open(ROOT / f'data/{sp}.jsonl'):
            r = json.loads(l); cid = r['clip_id']; C['n'] += 1
            if not (ROOT / 'data/clips' / f'{cid}.mp4').exists(): C['missing_clip'] += 1; bad.append((sp, cid, 'missing_clip')); continue
            m = man.get(cid)
            if not m: C['missing_frames'] += 1; bad.append((sp, cid, 'missing_frames')); continue
            a, b = map(int, re.findall(r'_(\d+)_(\d+)$', cid)[0]); fps = m['source_fps']; n = m['source_frames']
            if abs(n - (b - a)) > 2: C['length_mismatch'] += 1; bad.append((sp, cid, f'length n={n} name={b - a}'))
            hits = [s['hit_timestamp_second'] - a / fps for s in raw[cid]['rally']]
            if min(hits) < 0 or max(hits) > n / fps: C['hit_outside_clip'] += 1; bad.append((sp, cid, f'hits {min(hits):.2f}..{max(hits):.2f} dur {n / fps:.2f}'))
            last_frame_t = m['frames'][-1]['source_index'] / fps
            if last_frame_t < max(hits): C['last_frame_before_last_hit'] += 1
            tail_gap.append(last_frame_t - max(hits)); lead.append(hits[0])
            T = n / fps; exp = min(8 if T <= 5 else 12 if T <= 10 else 16 if T <= 20 else 24 if T <= 25 else 32, 16)
            if len(m['frames']) != exp: C['frame_count_rule_mismatch'] += 1
            C[f'frames_{len(m["frames"])}'] += 1
        s = sorted(tail_gap)
        res[sp] = {**C, 'first_hit_after_clip_start_s_median': round(sorted(lead)[len(lead) // 2], 2) if lead else None,
                   'last_frame_minus_last_hit_s': {'min': round(s[0], 2), 'median': round(s[len(s) // 2], 2), 'max': round(s[-1], 2)} if s else None}
    res['problems_first20'] = bad[:20]; res['problem_count'] = len(bad)
    (ROOT / 'results').mkdir(exist_ok=True); (ROOT / 'results/alignment_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
