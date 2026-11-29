"""labels_human.csv 형식 점검(정확도 계산 없음, 자동 추정값을 읽거나 출력하지 않음).
사용: python -I -B check_labels.py [labels_human.csv]
점검: 24개 포인트 모두 있는지, certainty 값, '확실'이면 프레임·타구 선수 필수, 프레임이 검수 영상 범위 안인지, '불확실'이면 후보 범위 형식.
"""
import csv, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CK, HK, FK, RK = 'certainty(확실/불확실/판단불가)', 'hitter_side(위쪽/아래쪽)', 'last_shot_frame', 'candidate_frames(불확실 시 후보 범위)'


def main(path):
    tmpl = {r['point_id']: r for r in csv.DictReader(open(ROOT / 'review/labels_template_v2.csv', encoding='utf-8-sig'))}
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    errs, cnt = [], {'확실': 0, '불확실': 0, '판단불가': 0, '(빈칸)': 0}
    ids = [r['point_id'] for r in rows]
    for m in sorted(set(tmpl) - set(ids)): errs.append(f'{m}: 행 없음')
    for d in sorted({i for i in ids if ids.count(i) > 1}): errs.append(f'{d}: 중복 행')
    for r in rows:
        pid = r['point_id']; t = tmpl.get(pid)
        if t is None: errs.append(f'{pid}: 검수 대상이 아님'); continue
        c = (r.get(CK) or '').strip(); cnt[c if c in cnt else '(빈칸)'] += 1
        if c not in ('확실', '불확실', '판단불가'): errs.append(f'{pid}: certainty 는 확실/불확실/판단불가 중 하나 (현재 "{c}")')
        f = (r.get(FK) or '').strip(); lo, hi = int(t['video_first_frame']), int(t['video_last_frame'])
        if c == '확실':
            if not f.isdigit(): errs.append(f'{pid}: 확실이면 last_shot_frame(숫자) 필수')
            elif not lo <= int(f) <= hi: errs.append(f'{pid}: 프레임 {f} 가 영상 범위 {lo}–{hi} 밖')
            if (r.get(HK) or '').strip() not in ('위쪽', '아래쪽'): errs.append(f'{pid}: 확실이면 hitter_side(위쪽/아래쪽) 필수')
        elif f:
            errs.append(f'{pid}: {c or "빈칸"} 인데 last_shot_frame 이 적혀 있음 — 확실하지 않으면 비우고 후보 범위에 적기')
        if c == '불확실':
            v = (r.get(RK) or '').strip()
            if v and not (v.count('-') == 1 and all(x.strip().isdigit() for x in v.split('-'))):
                errs.append(f'{pid}: 후보 범위 형식은 시작-끝 (예: 1830-1840)')
    print('certainty 개수:', cnt)
    print('형식 오류 없음 — 평가 실행 가능' if not errs else '형식 오류:\n  ' + '\n  '.join(errs))
    return not errs


if __name__ == '__main__':
    sys.exit(0 if main(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'labels_human.csv') else 1)
