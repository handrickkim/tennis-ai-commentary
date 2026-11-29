"""데이터 검증(학습 없음) → results/validation.json, results/template_A_outputs.jsonl
같은 자동 점검 함수(check_text)를 평가 단계에서도 재사용한다(평가 계획 참고)."""
from __future__ import annotations
import hashlib, json, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent; EXP = HERE.parent
sys.path.insert(0, str(HERE))
import phrase_bank as PB, build_data as BD  # noqa: E402

FORBIDDEN = ['포핸드', '백핸드', '발리', '스매시', '스매쉬', '드롭', '드랍', '로브', '슬라이스', '크로스', '다운더라인', '다운 더 라인', '역방향',
             '랠리', '구째', '번째 타구', '스트로크', '게임 포인트', '브레이크', '세트', '점수', '긴 랠리', '길게', '짧게']
FIN_WORDS = {'서브 에이스': (['에이스'], ['서비스 위너', '더블폴트']), '서비스 위너': (['서비스 위너'], ['에이스', '더블폴트']),
             '더블폴트': (['더블폴트'], ['에이스', '서비스 위너']), '위너': (['위너'], ['서비스 위너', '에이스', '더블폴트']),
             '아웃': (['아웃', '라인', '코트 밖'], ['네트', '위너', '에이스', '더블폴트']), '네트 실수': (['네트'], ['아웃', '위너', '에이스', '더블폴트'])}
ALL_NAMES = BD.TRAIN_NAMES + BD.TEST_NAMES + BD.EXCLUDED_NAMES


def sentences(t): return [s for s in re.split(r'(?<=[.!?])\s+', t.strip()) if s]


def check_text(text, inp):
    """입력 3항목 기준 자동 점검. 사람 판정을 대신하지 않는다."""
    S, W, F = inp['server'], inp['point_winner'], inp['finish_type']
    need, bad = FIN_WORDS.get(F, ([], []))
    others = [n for n in ALL_NAMES if n not in (S, W) and n in text and not any(n in x and n != x for x in (S, W))]
    return {'empty': not text.strip(), 'forbidden': [w for w in FORBIDDEN if w in text], 'winner_named': W in text,
            'finish_word': any(w in text for w in need), 'other_finish_word': [w for w in bad if w in text and not (w == '위너' and '서비스 위너' in text and F == '서비스 위너')],
            'other_names': others, 'n_sentences': len(sentences(text))}


def ok(c): return not c['empty'] and not c['forbidden'] and c['winner_named'] and c['finish_word'] and not c['other_finish_word'] and not c['other_names'] and 1 <= c['n_sentences'] <= 2


def rd(p): return [json.loads(l) for l in (HERE / 'data' / p).read_text().splitlines() if l.strip()]


def main():
    tr, tg, tp, fs = rd('train.jsonl'), rd('test_gold_events.jsonl'), rd('test_pipeline_v3.jsonl'), rd('fewshot.jsonl')
    rep = {}
    # 1. 문장 묶음 자체(이름 대입 후, 받침 있는/없는 이름 둘 다)
    bank_fail = []
    for (F, ws), L in PB.BANK.items():
        for i in range(len(L)):
            for S, W in (('셸턴', '정현'), ('루드', '룬'), ('위쪽 선수', '아래쪽 선수')):
                w = S if ws else W; t = PB.render(F, ws, i, S, w); c = check_text(t, {'server': S, 'point_winner': w, 'finish_type': F})
                if not ok(c): bank_fail.append({'key': [F, ws], 'variant': i, 'text': t, 'check': c})
    rep['bank'] = {'combos': len(PB.BANK), 'sentences': sum(len(v) for v in PB.BANK.values()), 'fail': bank_fail}
    rep['particle_samples'] = [PB.render('더블폴트', False, 0, '셸턴', '정현'), PB.render('아웃', False, 5, '정현', '루드'), PB.render('위너', False, 2, '셸턴', '룬'),
                               PB.render('서브 에이스', True, 3, '오제알리아심', '오제알리아심')]
    # 2. 학습 정답 점검
    fails = [(t['example_id'], t['target'], check_text(t['target'], t['input'])) for t in tr if not ok(check_text(t['target'], t['input']))]
    rep['train_targets'] = {'n': len(tr), 'fail': fails, 'distinct_targets': len({t['target'] for t in tr}),
                            'variant_use_per_combo': {f'{k[0]}|{k[1]}': dict(Counter(t['bank_variant'] for t in tr if tuple(t['bank_key']) == k)) for k in PB.BANK},
                            'max_share_same_variant_within_combo': max(max(Counter(t['bank_variant'] for t in tr if tuple(t['bank_key']) == k).values()) / sum(1 for t in tr if tuple(t['bank_key']) == k) for k in PB.BANK if any(tuple(t['bank_key']) == k for t in tr)),
                            'top_openings': Counter(t['target'][:6] for t in tr).most_common(5),
                            'all_review_status': dict(Counter(t['review_status'] for t in tr))}
    # 3. 분포
    real = [t for t in tr if t['augmentation'] is None]
    rep['distribution'] = {'train_real_by_finish': dict(Counter(t['input']['finish_type'] for t in real)),
                           'train_real_by_combo': dict(Counter(f"{t['input']['finish_type']}|{'서버 득점' if t['input']['server'] == t['input']['point_winner'] else '리시버 득점'}" for t in real)),
                           'train_examples_by_finish': dict(Counter(t['input']['finish_type'] for t in tr)),
                           'train_real_by_session': dict(Counter(t['session_id'] for t in real)),
                           'test_gold_by_finish': dict(Counter(t['input']['finish_type'] for t in tg)),
                           'test_gold_by_combo': dict(Counter(f"{t['input']['finish_type']}|{'서버 득점' if t['input']['server'] == t['input']['point_winner'] else '리시버 득점'}" for t in tg)),
                           'test_pipeline_v3_by_finish': dict(Counter(t['input']['finish_type'] for t in tp)),
                           'test_pipeline_inconsistent_combo': [t['example_id'] for t in tp if not t['consistent_combo']],
                           'test_pipeline_e1_undecided': [t['example_id'] for t in tp if t['e1_undecided']]}
    # 4. 누수
    trg, teg = {t['group_id'] for t in tr}, {t['group_id'] for t in tg} | {t['group_id'] for t in tp}
    txt_train = json.dumps([t['input'] for t in tr] + [t['target'] for t in tr], ensure_ascii=False)
    rep['leakage'] = {'group_overlap_train_test': sorted(trg & teg), 'augment_groups_single_split': all(t['split'] == 'train' for t in tr),
                      'test_names_in_train': [n for n in BD.TEST_NAMES if n in txt_train], 'excluded_names_in_train': [n for n in BD.EXCLUDED_NAMES if n in txt_train],
                      'af_ids_anywhere': any('AF' in t['group_id'] for t in tr + tg + tp), 'za_set2_in_train': [t['group_id'] for t in tr if t['group_id'].startswith('ZA_S2_')],
                      'fewshot_from_train': all(f['split'] == 'train' for f in fs), 'test_has_targets': any('target' in t for t in tg + tp)}
    # 5. 토큰 길이(CPU, 토크나이저만)
    sys.path.insert(0, str(EXP / 'finetune-20261121-d9de859ba5')); import common as C
    proc = C.load_processor(); tok = proc.tokenizer; L = []
    for t in tr:
        msgs = [{'role': 'user', 'content': [{'type': 'text', 'text': BD.INSTRUCTION + '\n\n입력:\n' + json.dumps(t['input'], ensure_ascii=False)}]},
                {'role': 'assistant', 'content': [{'type': 'text', 'text': t['target']}]}]
        L.append(len(tok(proc.apply_chat_template(msgs, tokenize=False), add_special_tokens=False)['input_ids']))
    rep['tokens_train_example'] = {'min': min(L), 'max': max(L), 'mean': round(sum(L) / len(L), 1)}
    # 6. 규칙 기준선 A 출력(모델 없음)
    outA = []
    for name, rows in (('test_gold_events', tg), ('test_pipeline_v3', tp)):
        for t in rows:
            txt, st = PB.rule_template(t['input']); c = check_text(txt, t['input'])
            outA.append({'split': name, 'example_id': t['example_id'], 'input': t['input'], 'text': txt, 'status': st, 'auto_ok': ok(c), 'check': c})
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results/template_A_outputs.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in outA))
    rep['template_A'] = {n: {'n': sum(r['split'] == n for r in outA), 'auto_ok': sum(r['auto_ok'] for r in outA if r['split'] == n),
                             'inconsistent_input': sum(r['status'] != 'ok' for r in outA if r['split'] == n)} for n in ('test_gold_events', 'test_pipeline_v3')}
    rep['data_manifest_sha256'] = hashlib.sha256((HERE / 'data/manifest.json').read_bytes()).hexdigest()
    (HERE / 'results/validation.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(rep, ensure_ascii=False, indent=1)[:6000])


if __name__ == '__main__':
    main()
