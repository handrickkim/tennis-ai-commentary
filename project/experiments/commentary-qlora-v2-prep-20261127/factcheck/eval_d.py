"""D = C(QLoRA v2 Seed 42 저장 출력) + 사실 점검기 + A 대체 — 새 생성·학습 없음. ZA 2세트 50 은 개발 데이터(점검기를 이 출력을 보고 만듦).
입력: ../results_eval/outputs.jsonl(해시 확인), ../results_eval/claude_manual_judgments.json(Claude 원문 판정 — 점검기 검출률 기준),
      ../data/test_gold_events.jsonl(종단 정답). players = 설정 이름(즈베레프·알카라스) 또는 판단불가 시 위치 표현
출력: d_outputs.jsonl, d_summary.json
"""
from __future__ import annotations
import hashlib, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent; P = HERE.parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(P))
import factcheck as FC, eval_metrics as EM, phrase_bank as PB  # noqa: E402

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
NAT_A = {('서브 에이스', True): 4, ('서비스 위너', True): 4, ('더블폴트', False): 4, ('위너', True): 3, ('위너', False): 4, ('아웃', True): 3, ('아웃', False): 3, ('네트 실수', True): 3, ('네트 실수', False): 3}


def players(inp): return ['위쪽 선수', '아래쪽 선수'] if inp['server'].endswith(' 선수') else ['즈베레프', '알카라스']


def main():
    outp = P / 'results_eval/outputs.jsonl'; assert sha(outp) == (P / 'results_eval/outputs.sha256').read_text().strip()
    R = rd(outp); gold = {t['example_id']: t['input'] for t in rd(P / 'data/test_gold_events.jsonl')}
    MJ = {(r['split'], r['method'], r['example_id']): r for r in json.loads((P / 'results_eval/claude_manual_judgments.json').read_text())['rows']}
    rows = []
    for r in R:
        if r['method'] != 'C_qlora_v2': continue
        text, src, chk = FC.decide(r['input'], players(r['input']), r['text'])
        rows.append({'split': r['split'], 'example_id': r['example_id'], 'input': r['input'], 'c_text': r['text'], 'd_text': text, 'source': src, 'check': chk})
    (HERE / 'd_outputs.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows))
    summ = {'note': 'ZA 2세트 50 = 개발 데이터(점검기를 이 C 출력을 보고 만듦) — 개발 성능', 'judge': '사실·자연스러움 = Claude 원문 판정(사람 평가 아님)'}
    for split in ('test_gold_events', 'test_pipeline_v3'):
        xs = [x for x in rows if x['split'] == split]; s = {}
        src = Counter(x['source'] for x in xs); s['sources'] = dict(src)
        s['qlora_kept_rate'] = round(src['C_qlora'] / len(xs), 3); s['fallback_A_rate'] = round(src['A_fallback'] / len(xs), 3); s['hold_rate'] = round(src['hold_inconsistent_input'] / len(xs), 3)
        # 점검기 검출(기준 = C 원문 판정, 모순 입력 제외)
        tp = fn = fp = tn = 0
        for x in xs:
            mj = MJ[(split, 'C_qlora_v2', x['example_id'])]['fact_ok']
            if mj is None or x['check'] is None: continue
            flagged = x['check']['verdict'] != 'pass'
            tp += (mj == 0 and flagged); fn += (mj == 0 and not flagged); fp += (mj == 1 and flagged); tn += (mj == 1 and not flagged)
        s['checker'] = {'errors_in_C': tp + fn, 'detected': tp, 'missed': fn, 'detection_rate': None if tp + fn == 0 else round(tp / (tp + fn), 3),
                        'miss_rate': None if tp + fn == 0 else round(fn / (tp + fn), 3), 'correct_in_C': fp + tn, 'false_alarm': fp, 'false_alarm_rate': round(fp / (fp + tn), 3) if fp + tn else None}
        # 방식별 입력 기준 사실(원문 판정) · 자연스러움
        meth = {}
        for m in ('A_template', 'B_base_fewshot', 'C_qlora_v2'):
            mm = [MJ[(split, m, x['example_id'])] for x in xs]; f = [z['fact_ok'] for z in mm if z['fact_ok'] is not None]
            meth[m] = {'fact_vs_input': f'{sum(f)}/{len(f)}', 'naturalness': round(sum(z['naturalness'] for z in mm) / len(mm), 2)}
        df, dn = [], []
        for x in xs:
            if x['source'] == 'C_qlora': mj = MJ[(split, 'C_qlora_v2', x['example_id'])]; df.append(mj['fact_ok']); dn.append(mj['naturalness'])
            elif x['source'] == 'A_fallback': df.append(1); dn.append(NAT_A[(x['input']['finish_type'], x['input']['server'] == x['input']['point_winner'])])
        meth['D_qlora_check_A'] = {'fact_vs_input': f'{sum(df)}/{len(df)}', 'naturalness': round(sum(dn) / len(dn), 2), 'hold_messages': src['hold_inconsistent_input']}
        s['methods'] = meth
        # 자동 지표(입력 기준) + 종단(정답 이벤트·정답 이름 기준, 평가 2만)
        auto = {}
        for m in ('A_template', 'B_base_fewshot', 'C_qlora_v2'):
            rr = [r for r in R if r['split'] == split and r['method'] == m]
            auto[m] = {'vs_input': EM.aggregate([{'text': r['text'], 'input': r['input'], 'eos': r['eos']} for r in rr])}
            if split == 'test_pipeline_v3': auto[m]['end_to_end'] = EM.aggregate([{'text': r['text'], 'input': gold[r['example_id']], 'eos': r['eos']} for r in rr])
        auto['D_qlora_check_A'] = {'vs_input': EM.aggregate([{'text': x['d_text'], 'input': x['input']} for x in xs])}
        if split == 'test_pipeline_v3': auto['D_qlora_check_A']['end_to_end'] = EM.aggregate([{'text': x['d_text'], 'input': gold[x['example_id']]} for x in xs])
        s['auto'] = {m: {k: {kk: v[kk] for kk in ('fact_winner', 'fact_finish', 'fact_all3', 'hallucination_rate', 'distinct_ratio', 'memorization_exact')} for k, v in d.items()} for m, d in auto.items()}
        summ[split] = s
    (HERE / 'd_summary.json').write_text(json.dumps(summ, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
