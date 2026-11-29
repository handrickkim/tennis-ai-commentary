"""labels_human.csv 내용 모순 검사(읽기만 함). 형식 검사(check_labels.py)가 잡지 못하는 항목:
- 확실성 vs 메모 (확실인데 메모가 '특정하기 어려움/불확실로 기록' 등)
- 타구 선수 vs 메모 ('마지막 타구는 <이름>의 …' 와 메모 안 '<위쪽|아래쪽> 선수(<이름>)' 대응)
- 타구 선수·visible 빈칸, 메모 끊김
사용: python consistency_check.py [labels_csv]   (종료 코드 1 = 문제 있음)
"""
import csv, re, sys
from pathlib import Path

P = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / 'lastshot-feasibility-20261124/labels_human.csv'
CK, HK, VK = 'certainty(확실/불확실/판단불가)', 'hitter_side(위쪽/아래쪽)', 'visible(yes/unclear/outside_window)'
UNSURE = ('특정하기 어려', "'불확실'", '불확실로', '확인되지 않', '판단하기 어려', '추정')
ENDS = ('.', '다', '함', '됨', '임', '음', ')', '참고')
problems = []
for r in csv.DictReader(open(P, encoding='utf-8-sig')):
    pid, c, h, v, n = r['point_id'], r[CK].strip(), r[HK].strip(), r[VK].strip(), r['note'].strip()
    add = lambda msg: problems.append((pid, msg))
    if c == '확실' and any(w in n for w in UNSURE):
        add(f"확실성='확실'인데 메모에 불확실 표현: {[w for w in UNSURE if w in n]}")
    if c in ('확실', '불확실') and not h:
        add('타구 선수 빈칸')
    if not v:
        add('visible 빈칸')
    if n and not n.endswith(ENDS):
        add(f'메모가 문장 중간에서 끝남: …{n[-15:]!r}')
    side_of = {name: side for side, name in re.findall(r'(위쪽|아래쪽) 선수\((\S+?)\)', n)}
    m = re.search(r'마지막 타구는 (위쪽|아래쪽) 선수', n)
    said = m.group(1) if m else None
    if not said:
        m = re.search(r'마지막 타구는 (\S+?)의', n)
        said = side_of.get(m.group(1)) if m else None
    if said and h and said != h:
        add(f"타구 선수='{h}'인데 메모는 '{said}' 선수의 마지막 타구")
for pid, msg in problems:
    print(f'{pid}: {msg}')
print(f'모순·누락 {len(problems)}건' if problems else '내용 모순 없음')
sys.exit(1 if problems else 0)
