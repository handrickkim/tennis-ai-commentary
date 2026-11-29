"""평가 지표(자동 부분) — 학습 후 A/B/C 출력에 적용. 사람 판정(사실 확인·자연스러움)은 별도 표로 받는다.

1 생성 성공률   : 빈 출력 아님 + EOS 종료 + 1~3문장
2 사실 일치율   : 득점 선수(득점자 이름 포함 & 실점자를 득점자로 쓰지 않음), 종료 방식(용어 포함 & 다른 종료 용어 없음), 서버(서브/서버/리시버 표현 또는
                  에이스·서비스 위너·더블폴트) — 자동 판정 후 사람 확인으로 확정
3 환각률        : 금지 표현(타구 종류·타구 수·랠리·점수·경기 상황) 또는 입력에 없는 이름이 1개 이상인 출력 비율 + 사람 판정
4 반복률        : (a) 출력 안 같은 구절(6자 이상) 반복 — 이름을 자리표시로 바꾼 뒤 판정(이름·'선수가' 반복은 반복으로 세지 않음, 2026-11-27 A 점검에서 오탐 확인) (b) 포인트 간 같은 문장(이름 자리표시화 후) 비율 (c) 서로 다른 문장 수 / 출력 수
5 학습 문장 암기율: 이름을 자리표시로 바꾼 출력이 학습 정답 패턴(86)과 정확히 같은 비율 / 유사도 ≥ 0.9 비율
6 자연스러움    : 사람 1–5점(방식 이름 가린 표). 자동 점수로 대신하지 않음
"""
from __future__ import annotations
import difflib, json, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import validate_data as VD  # noqa: E402

JOSA = r'(이|가|은|는|을|를|의|에게|과|와|으로|로)?'
STATE = r'(서브 게임|게임 포인트|브레이크|세트 포인트|매치 포인트|듀스|어드밴티지|앞서|리드|분위기|흐름)'


def placeholder(text, inp):
    S, W = inp['server'], inp['point_winner']
    t = re.sub(re.escape(S) + JOSA, '{S}', text)
    if W != S: t = re.sub(re.escape(W) + JOSA, '{W}', t)
    return t


def pattern_forms(bank_json=HERE / 'data/final_bank.json'):
    B = json.loads(Path(bank_json).read_text())['bank']
    return {k: [re.sub(r'\{([SW])[^}]*\}', r'{\1}', p['template']) for p in v] for k, v in B.items()}


def score_one(text, inp, eos=True):
    S, W, F = inp['server'], inp['point_winner'], inp['finish_type']
    c = VD.check_text(text, inp); sents = VD.sentences(text)
    loser_as_scorer = W != S and bool(re.search(re.escape(S) + r'(이|가)\s*(득점|포인트를\s*(가져|얻|따|챙))', text))
    return {'success': (not c['empty']) and eos and 1 <= len(sents) <= 3,
            'winner_ok': c['winner_named'] and not loser_as_scorer, 'finish_ok': c['finish_word'] and not c['other_finish_word'],
            'server_ok': bool(re.search(r'서브|서버|리시버', text)) or F in ('서브 에이스', '서비스 위너', '더블폴트'),
            'hallucination': bool(c['forbidden'] or c['other_names'] or re.search(STATE, text)),
            'hallucination_terms': c['forbidden'] + c['other_names'] + re.findall(STATE, text),
            'intra_repeat': bool(re.search(r'(.{6,}).*\1', placeholder(text, inp))), 'placeholder_text': placeholder(text, inp)}


def aggregate(outputs, forms=None):
    """outputs: [{'text','input','eos'(선택)}] → 지표 dict"""
    forms = forms or pattern_forms(); allf = [f for v in forms.values() for f in v]
    rows = [score_one(o['text'], o['input'], o.get('eos', True)) for o in outputs]; n = len(rows)
    ph = [r['placeholder_text'] for r in rows]
    mem_exact = sum(p in allf for p in ph); mem_near = sum(max(difflib.SequenceMatcher(None, p, f).ratio() for f in allf) >= 0.9 for p in ph)
    cnt = Counter(ph)
    rate = lambda k: round(sum(r[k] for r in rows) / n, 4)
    return {'n': n, 'success_rate': rate('success'), 'fact_winner': rate('winner_ok'), 'fact_finish': rate('finish_ok'), 'fact_server': rate('server_ok'),
            'fact_all3': round(sum(r['winner_ok'] and r['finish_ok'] and r['server_ok'] for r in rows) / n, 4),
            'hallucination_rate': rate('hallucination'), 'intra_repeat_rate': rate('intra_repeat'),
            'cross_point_duplicate_rate': round(sum(c for c in cnt.values() if c > 1) / n, 4), 'distinct_ratio': round(len(cnt) / n, 4),
            'memorization_exact': round(mem_exact / n, 4), 'memorization_ge_0.9': round(mem_near / n, 4)}


if __name__ == '__main__':   # 점검: 규칙 기준선 A 출력에 적용
    A = [json.loads(l) for l in (HERE / 'results/template_A_outputs.jsonl').read_text().splitlines()]
    for s in ('test_gold_events', 'test_pipeline_v3'):
        print(s, json.dumps(aggregate([{'text': a['text'], 'input': a['input']} for a in A if a['split'] == s]), ensure_ascii=False))
