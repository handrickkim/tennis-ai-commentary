"""검수표 생성 + 엄격 자동 점검 + 패턴·분포 통계 (학습·GPU 없음).
출력: review/review_table.csv(사용자 결정 칸 user_decision), review/review_table.md, review/review_stats.json"""
from __future__ import annotations
import csv, difflib, json, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import phrase_bank as PB, review_r1 as RV, validate_data as VD  # noqa: E402

PAIRS = [('셸턴', '정현'), ('루드', '후르카치'), ('위쪽 선수', '아래쪽 선수')]   # 받침 있음 / 없음 / 위치 표현
SUBJECTIVE = ['깔끔', '위력', '과감', '아쉬운', '쉬운', '결정적', '힘으로', '흔든', '강한', '멋진', '완벽', '환상', '놀라운']
SCORE_VERB = r'(득점|포인트를\s*(가져|얻|따|챙))'
COMBO_KO = lambda k: f"{k[0]} / {'서버 득점' if k[1] else '리시버 득점'}"


def strict(tmpl, key):
    F, ws = key; issues = []
    for S, R_ in PAIRS:
        W = S if ws else R_; t = PB._fill(tmpl, S, W); inp = {'server': S, 'point_winner': W, 'finish_type': F}
        c = VD.check_text(t, inp)
        if not VD.ok(c): issues.append(f'기본 점검 실패 {c}')
        if F == '서브 에이스' and re.search(r'닿았|받아냈|받아낸|건드렸|건드리긴|리턴이', t): issues.append('R2 에이스인데 접촉·리턴 서술')
        if F == '서비스 위너':
            if not re.search(r'리턴|건드|닿|받아 넘기|라켓에 맞은', t): issues.append('R2 서비스 위너인데 접촉·리턴 실패 서술 없음(에이스와 구분 안 됨)')
            if re.search(r'받아냅니다|받아낸 공|리턴합니다', t): issues.append('R2 리턴 성공처럼 서술')
        if F == '더블폴트' and re.search(r'리턴', t): issues.append('R2 더블폴트인데 리턴 서술')
        if not ws and re.search(re.escape(S) + r'(이|가)\s*' + SCORE_VERB, t): issues.append('R1 서버(실점자)를 득점자로 서술')
        if F in ('아웃', '네트 실수'):
            loser = R_ if ws else S; err = rf'(의\s*(타구|공|실수|범실|아웃|네트)|이\s*친|가\s*친)'
            if ws and re.search(re.escape(S) + err, t): issues.append('R1 득점한 서버를 실수한 선수로 서술')
            if not ws and re.search(re.escape(W) + err, t): issues.append('R1 득점한 리시버를 실수한 선수로 서술')
        if F not in ('서브 에이스', '서비스 위너', '더블폴트') and not re.search(r'서브|서버|리시버', t): issues.append('R3 서버 정보 없음')
        sub = [w for w in SUBJECTIVE if w in t]
        if sub: issues.append(f'R5 주관 수식 {sub}')
    return sorted(set(issues))


def norm(t): return re.sub(r'\{[SW][^}]*\}', 'X', t)


def main():
    rows = []
    for key, L in PB.BANK.items():
        for i, tmpl in enumerate(L):
            v, why, rev = RV.REVIEW[key][i]
            rows.append({'id': f'B{list(PB.BANK).index(key)}-{i}', 'combo': COMBO_KO(key), 'key': key, 'kind': '기존', 'template': tmpl, 'claude_verdict': v, 'claude_issue': why})
            if rev: rows.append({'id': f'B{list(PB.BANK).index(key)}-{i}r', 'combo': COMBO_KO(key), 'key': key, 'kind': '수정안', 'template': rev, 'claude_verdict': 'pending', 'claude_issue': f'기존 {i}번 수정'})
        for j, tmpl in enumerate(RV.NEW[key]):
            rows.append({'id': f'N{list(PB.BANK).index(key)}-{j}', 'combo': COMBO_KO(key), 'key': key, 'kind': '신규', 'template': tmpl, 'claude_verdict': 'pending', 'claude_issue': ''})
    for key, tmpl in PB.TEMPLATE.items():
        v, why, rev = RV.TEMPLATE_REVIEW[key]
        rows.append({'id': f'A{list(PB.TEMPLATE).index(key)}', 'combo': COMBO_KO(key), 'key': key, 'kind': 'A 템플릿', 'template': tmpl, 'claude_verdict': v, 'claude_issue': why})
        if rev: rows.append({'id': f'A{list(PB.TEMPLATE).index(key)}r', 'combo': COMBO_KO(key), 'key': key, 'kind': 'A 수정안', 'template': rev, 'claude_verdict': 'pending', 'claude_issue': '기존 A 수정'})
    # 자동 점검·예시·근접 중복(같은 조합, 사용 후보 = pass·수정안·신규, 그리고 A 템플릿과)
    usable = lambda r: r['kind'] in ('기존', '수정안', '신규') and r['claude_verdict'] in ('pass', 'pending')
    for r in rows:
        F, ws = r['key']; S, R_ = PAIRS[0]
        r['example(셸턴·정현)'] = PB._fill(r['template'], S, S if ws else R_)
        r['example(위치 표현)'] = PB._fill(r['template'], '위쪽 선수', '위쪽 선수' if ws else '아래쪽 선수')
        r['auto_issues'] = '; '.join(strict(r['template'], r['key'])) or '없음'
        near = []
        for o in rows:
            if o is r or o['key'] != r['key'] or not (usable(o) or o['kind'] == 'A 템플릿'): continue
            s = difflib.SequenceMatcher(None, norm(r['template']), norm(o['template'])).ratio()
            if s >= 0.75: near.append(f"{o['id']}({s:.2f})")
        r['near_duplicates'] = ', '.join(near)
        r['near_A_template'] = max([difflib.SequenceMatcher(None, norm(r['template']), norm(o['template'])).ratio() for o in rows if o['key'] == r['key'] and o['kind'] in ('A 템플릿', 'A 수정안')] or [0])
        r['user_decision'] = ''
    out = HERE / 'review'; out.mkdir(exist_ok=True)
    cols = ['id', 'combo', 'kind', 'template', 'example(셸턴·정현)', 'example(위치 표현)', 'claude_verdict', 'claude_issue', 'auto_issues', 'near_duplicates', 'near_A_template', 'user_decision']
    with open(out / 'review_table.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, cols, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    md = ['# 해설 문장 검수표 (1차, Claude 의견 — 최종 승인은 user_decision)', '',
          '판정: pass = 그대로 사용 가능(승인 대기) · revise = 문제 있음(수정안 별도 행) · reject = 제외 · pending = 새 문장(승인 전 미사용)', '']
    for key in PB.BANK:
        md += [f'## {COMBO_KO(key)}', '', '| ID | 구분 | 예시 (서버 셸턴, 리시버 정현) | 판정 | 문제 / 자동 점검 | 근접 중복 |', '|---|---|---|---|---|---|']
        for r in rows:
            if r['key'] == key:
                prob = ' / '.join(x for x in (r['claude_issue'], '' if r['auto_issues'] == '없음' else '자동: ' + r['auto_issues']) if x)
                md.append(f"| {r['id']} | {r['kind']} | {r['example(셸턴·정현)']} | {r['claude_verdict']} | {prob or '—'} | {r['near_duplicates'] or '—'} |")
        md.append('')
    (out / 'review_table.md').write_text('\n'.join(md) + '\n')
    # 통계
    tr = [json.loads(l) for l in (HERE / 'data_v0_unreviewed/train.jsonl').read_text().splitlines()]
    real_per = Counter(tuple(t['bank_key']) for t in tr if t['augmentation'] is None)
    te = [json.loads(l) for l in (HERE / 'data_v0_unreviewed/test_gold_events.jsonl').read_text().splitlines()]
    te_per = Counter((t['input']['finish_type'], t['input']['server'] == t['input']['point_winner']) for t in te)
    stats = {'counts': dict(Counter((r['kind'], r['claude_verdict']) for r in rows).items().__iter__()) and {f'{k[0]}|{k[1]}': v for k, v in Counter((r['kind'], r['claude_verdict']) for r in rows).items()},
             'auto_issue_rows': [(r['id'], r['kind'], r['claude_verdict'], r['auto_issues']) for r in rows if r['auto_issues'] != '없음'],
             'per_combo': {}}
    for key in PB.BANK:
        rk = [r for r in rows if r['key'] == key]
        n0 = sum(r['kind'] == '기존' for r in rk); npass = sum(r['kind'] == '기존' and r['claude_verdict'] == 'pass' for r in rk)
        nrev = sum(r['kind'] == '수정안' for r in rk); nnew = sum(r['kind'] == '신규' for r in rk)
        ex = real_per.get(key, 0) * 4
        stats['per_combo'][COMBO_KO(key)] = {'train_real_points': real_per.get(key, 0), 'train_examples': ex, 'test_gold_points': te_per.get(key, 0),
                                             'patterns_v0_unreviewed': n0, 'patterns_pass_only': npass, 'patterns_if_all_pending_approved': npass + nrev + nnew,
                                             'examples_per_pattern_pass_only': round(ex / npass, 1) if npass else None,
                                             'examples_per_pattern_all': round(ex / (npass + nrev + nnew), 1)}
    stats['training_candidates_near_A>=0.80'] = [(r['id'], round(r['near_A_template'], 2)) for r in rows if usable(r) and r['near_A_template'] >= 0.8]
    stats['totals'] = {'patterns_v0': sum(len(v) for v in PB.BANK.values()), 'patterns_pass_only': sum(v['patterns_pass_only'] for v in stats['per_combo'].values()),
                       'patterns_if_all_pending_approved': sum(v['patterns_if_all_pending_approved'] for v in stats['per_combo'].values())}
    (out / 'review_stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
