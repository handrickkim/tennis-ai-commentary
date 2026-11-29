"""기존 6종 종료 방식(서브 에이스·서비스 위너·더블폴트·위너·아웃·네트 실수)으로의 변환 검증.
(1) 기술형 라벨: test_stats 의 shot_description/outcome.reason 문자열(공식 주석)에서 직접 읽는다 — 테스트 20경기만 있음.
(2) 원시 규칙: train 에도 있는 원시 필드(type, shot_outcome, bounce_pos_xy, hitter, point_outcome)만으로 추정.
같은 클립에서 (2)를 (1)과 비교해 학습 데이터 변환 정확도를 잰다. 결과 → meta/label_mapping_eval.json, meta/labels_{train,test}.jsonl"""
import ast, collections as C, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HALF_W, HALF_L = 4.115, 11.885  # 단식 코트 반폭·반길이(m), court_coordinate: 원점=코트 중앙


def desc_label(m):
    """test_stats gpt 쪽 기술형 메타데이터 → (라벨 또는 None, 사유)."""
    o = m['outcome']; reason = o.get('reason', '').lower()
    if 'next_shot' in o: return None, 'first_serve_fault(포인트 아님)'
    if 'double fault' in reason: return '더블폴트', 'reason'
    if re.search(r'\bace\b', reason): return '서브 에이스', 'reason'
    if 'service winner' in reason: return '서비스 위너', 'reason'
    n = len(m['rally'])
    if 'winner' in reason: return '위너', 'reason'
    if 'error' in reason:
        if n == 2:  # 리턴 실수 → 서브가 돌아오지 않음
            return '서비스 위너?', 'return_error(정의 확인 필요)'
        if '(net' in reason: return '네트 실수', 'reason'
        if '(long' in reason or '(wide' in reason: return '아웃', 'reason'
        return None, 'error_without_location(아웃/네트 판별 불가)'
    return None, 'unknown:' + reason[:40]


def raw_label(m):
    """원시 필드만 사용(학습 데이터에도 있는 필드)."""
    r = m['rally']; po = m.get('point_outcome')
    if not r: return None, 'empty'
    last = r[-1]; so = last['shot_outcome']; n = len(r)
    if po is None: return None, 'no_point_outcome'
    if n == 1 and last['type'] == 'first serve' and so != 'winner': return None, 'first_serve_fault(포인트 아님)'
    if n == 1 and last['type'] == 'second serve' and so != 'winner': return '더블폴트', 'raw:2nd serve error'
    if n == 1 and so == 'winner': return '서브 에이스', 'raw:serve winner(에이스/서비스 위너 구분 없음)'
    if so == 'winner': return '위너', 'raw'
    if 'error' in so:
        if n == 2: return '서비스 위너?', 'raw:return error'
        b = last.get('bounce_pos_xy'); hy = last['hitter_pos_xy'][1] if last.get('hitter_pos_xy') else None
        if not b or b == 'null' or hy is None: return None, 'raw:no bounce'
        bx, by = b
        if by * hy > 0: return '네트 실수', 'raw:bounce on hitter side'   # 공이 자기 코트에 떨어짐 → 네트
        if abs(bx) > HALF_W or abs(by) > HALF_L: return '아웃', 'raw:bounce outside singles court'
        return None, 'raw:error but bounce in court(판별 불가)'
    return None, 'raw:unknown'


def main():
    ts = json.load(open(ROOT / 'downloads/github/data/tennis_data_test_stats_.json'))
    desc = {}
    for item in ts:
        conv = [t for t in item['conversations'] if t['from'] != 'system']; gs = [t['value'] for t in conv if t['from'] == 'gpt']
        for v, g in zip(item['videos'], gs):
            if 'Metadata:' in g: desc[v] = ast.literal_eval(g.split('Metadata: ', 1)[1])
    out = {}
    for split in ('train', 'test'):
        cnt, why = C.Counter(), C.Counter(); conf = C.Counter(); rows = []
        for line in open(ROOT / f'meta/rallies_{split}.jsonl'):
            r = json.loads(line); lab, w = raw_label(r['meta']); cnt[str(lab)] += 1; why[w] += 1
            row = {'video': r['video'], 'match_id': r['match_id'], 'raw_label': lab, 'raw_rule': w}
            if split == 'test' and r['video'] in desc:
                dl, dw = desc_label(desc[r['video']]); row.update(desc_label=dl, desc_rule=dw); conf[(str(dl), str(lab))] += 1
            rows.append(row)
        with open(ROOT / f'meta/labels_{split}.jsonl', 'w') as f:
            for row in rows: f.write(json.dumps(row, ensure_ascii=False) + '\n')
        out[split] = {'raw_label_counts': dict(cnt.most_common()), 'raw_rule_counts': dict(why.most_common())}
        if split == 'test':
            dcnt = C.Counter(str(k[0]) for k in conf.elements())
            agree = sum(v for (d, l), v in conf.items() if d == l and d != 'None')
            both = sum(v for (d, l), v in conf.items() if d != 'None' and l != 'None')
            per = {}
            for lab in ['서브 에이스', '서비스 위너?', '더블폴트', '위너', '아웃', '네트 실수']:
                tp = conf[(lab, lab)]; dn = sum(v for (d, l), v in conf.items() if d == lab); ln = sum(v for (d, l), v in conf.items() if l == lab)
                per[lab] = {'desc_n': dn, 'raw_n': ln, 'agree': tp, 'precision_raw': round(tp / ln, 3) if ln else None, 'recall_raw': round(tp / dn, 3) if dn else None}
            out['test'].update(matched_clips=sum(conf.values()), desc_label_counts=dict(dcnt.most_common()), raw_vs_desc_agree_when_both=f'{agree}/{both}',
                               per_label=per, confusion={f'{d} <- {l}': v for (d, l), v in conf.most_common()})
    json.dump(out, open(ROOT / 'meta/label_mapping_eval.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
