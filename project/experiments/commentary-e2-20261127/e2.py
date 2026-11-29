"""E2 — 영상 QLoRA(v3) 예측 → E1 이름 매핑 → 해설 생성 3방식 비교 (학습 없음, ZA 5포인트).

  select   : 포인트 5개 고정(정답·예측 미참조) → results/selection.json
  generate : 입력 이벤트(v3 저장 예측 3항목 + 서브 위치의 반대 = 리시버) → A 템플릿 / B Base few-shot / C 해설 QLoRA
             → 위치 해설 원문 + 이름 치환본 저장(results/generations.jsonl, 해시). 정답 라벨 미사용
  evaluate : 저장 해시 확인 후 자동 점검 + ZA 라벨·E1 정답과 비교 → results/e2_table.csv, results/e2_summary.json

고정 사항
- 선택: E1 의 ZA 80(세트·시작 순) 위치 round(k·79/4), k=0..4
- 입력: {"server_position","receiver_position","finish_type","point_winner"} — shot_count·shot_sequence 없음(만들지 않음)
- A: semiauto-commentary/domain.generate_template 그대로
- B: finetune-20261121 common.build_messages + fold M01 의 기존 fewshot.jsonl 2개(학습 세션 실제 예시) + Base(어댑터 비활성)
- C: finetune-20261121 adapters/match_session_M01/full (해설 QLoRA), few-shot 없음. B·C 는 같은 모델 적재, 같은 greedy 생성 설정(common.GENERATION)
- 이름: E1 매핑이 있으면 '(위쪽|아래쪽)( 선수)?' → '<이름> 선수' 치환(이름 = 설정 이름의 성 부분, 예: A.즈베레프 → 즈베레프). E1 판단불가면 치환 안 함(위치 표현 유지)
"""
from __future__ import annotations
import csv, hashlib, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; EXP = HERE.parent; PROJ = EXP.parent
FT = EXP / 'finetune-20261121-d9de859ba5'; E1 = EXP / 'serve-name-20261127'
V3 = EXP / 'mm-retrain-prep-20261124/runs/variable16/folds/zverev_alcaraz_match_01/predictions.jsonl'
ADAPTER = FT / 'adapters/match_session_M01/full'; FEWSHOT = FT / 'data/match_session_M01/fewshot.jsonl'
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}
RES = HERE / 'results'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def select():
    out = RES / 'selection.json'
    if out.exists(): raise FileExistsError(out)
    P = json.loads((E1 / 'results/e1_za_predictions.json').read_text())['points']
    idx = [round(k * (len(P) - 1) / 4) for k in range(5)]
    RES.mkdir(exist_ok=True)
    out.write_text(json.dumps({'rule': 'E1 ZA 80(세트·시작 순) 위치 round(k·79/4), k=0..4 — 정답·예측 미참조',
                               'e1_predictions_sha256': sha(E1 / 'results/e1_za_predictions.json'),
                               'positions': idx, 'point_ids': [P[i]['point_id'] for i in idx]}, ensure_ascii=False, indent=1) + '\n')
    print([P[i]['point_id'] for i in idx])


def inputs():
    sel = json.loads((RES / 'selection.json').read_text())['point_ids']
    v3 = {}
    for l in V3.read_text().splitlines():
        x = json.loads(l)
        if x['system'] == 'lora': v3[x['clip_id']] = x['pred']
    e1 = {p['point_id']: p for p in json.loads((E1 / 'results/e1_za_predictions.json').read_text())['points']}
    rows = []
    for pid in sel:
        p = v3[pid]; ev = {'server_position': p['server'], 'receiver_position': OPP.get(p['server']), 'finish_type': p['finish_type'], 'point_winner': p['point_winner']}
        mp = e1[pid]['mapping']
        rows.append({'point_id': pid, 'v3_pred': p, 'events': ev, 'e1_mapping': mp, 'e1_undecided': e1[pid]['undecided_reasons'],
                     'speech_names': None if not mp else {k: v.split('.')[-1] for k, v in mp.items()}})
    return rows


def name_sub(text, names):
    if not names: return text
    return re.sub(r'(위쪽|아래쪽)(\s*선수)?', lambda m: names[m.group(1)] + ' 선수', text)


def generate():
    out = RES / 'generations.jsonl'
    if out.exists(): raise FileExistsError(out)
    sys.path.insert(0, str(FT)); sys.path.insert(0, str(PROJ / 'semiauto-commentary'))
    import common as C
    from domain import generate_template
    from peft import PeftModel
    rows = inputs()
    shots = [(e['events'], e['target']) for e in map(json.loads, FEWSHOT.read_text().splitlines()) if e]
    processor = C.load_processor(); model = PeftModel.from_pretrained(C.load_base(training=False), ADAPTER); model.eval()
    recs = []
    for r in rows:
        tpl = generate_template(dict(r['events']))
        gens = {'A_template': {'text': tpl['text'], 'status': tpl['status'], 'validation': tpl['validation']}}
        for name, fs, use_adapter in (('B_base_fewshot', shots, False), ('C_commentary_qlora', (), True)):
            batch, _ = C.encode_prompt(processor, C.build_messages(r['events'], fs)); batch = {k: v.to(0) for k, v in batch.items()}
            if use_adapter:
                text, stats = C.generate(model, processor, batch)
            else:
                with model.disable_adapter():
                    text, stats = C.generate(model, processor, batch)
            gens[name] = {'text': text, 'stats': stats, 'input_tokens': int(batch['input_ids'].shape[1])}
        for g in gens.values():
            g['named_text'] = name_sub(g['text'], r['speech_names'])
        recs.append({**r, 'generations': gens})
        for k, g in gens.items(): print(r['point_id'], k, '|', g['named_text'], flush=True)
    meta = {'adapter_sha256': sha(ADAPTER / 'adapter_model.safetensors'), 'fewshot_sha256': sha(FEWSHOT), 'fewshot_clips': [json.loads(l)['clip_id'] for l in FEWSHOT.read_text().splitlines() if l.strip()],
            'generation': C.GENERATION, 'instruction': C.INSTRUCTION, 'e2_sha256': sha(__file__)}
    out.write_text(''.join(json.dumps({**rec, 'meta': meta}, ensure_ascii=False, default=str) + '\n' for rec in recs))
    (RES / 'generations.sha256').write_text(sha(out) + '\n')


SHOT_WORDS = ['포핸드', '백핸드', '발리', '스매시', '스매쉬', '드롭', '드랍', '로브', '슬라이스', '다운더라인', '다운 더 라인', '크로스', '리턴', '랠리', '구째', '패싱', '하프']
FINISH_WORDS = {'위너': ['위너'], '아웃': ['아웃', '벗어'], '네트 실수': ['네트'], '더블폴트': ['더블폴트'], '서브 에이스': ['에이스'], '서비스 위너': ['서비스 위너', '서브 위너']}


def auto_checks(text, ev):
    shots = [w for w in SHOT_WORDS if w in text]
    sents = [s.strip() for s in re.split(r'(?<=[.!?다])\s+', text) if s.strip()]
    rep = len(sents) != len(set(sents)) or bool(re.search(r'(.{6,}?)\1', text))
    return {'invented_shot_words': shots, 'finish_word_present': any(w in text for w in FINISH_WORDS.get(ev['finish_type'], [])),
            'repetition_flag': rep, 'n_sentences': len(sents), 'empty': not text.strip()}


def evaluate():
    g = RES / 'generations.jsonl'; assert sha(g) == (RES / 'generations.sha256').read_text().strip(), '생성 결과 변경됨'
    recs = [json.loads(l) for l in g.read_text().splitlines()]
    G = {json.loads(l)['clip_id']: json.loads(l) for l in (EXP / 'za-adapt-20261125/data/view_za_split.jsonl').read_text().splitlines() if l.strip()}
    truth = json.loads((E1 / 'results/e1_truth_visual.json').read_text())['serve_row']; rn = json.loads((E1 / 'config/za_match.json').read_text())['row_names']
    manual = json.loads((HERE / 'manual_review.json').read_text()) if (HERE / 'manual_review.json').exists() else {}
    rows = []
    for r in recs:
        gl = G[r['point_id']]; srv = rn[str(truth[r['point_id']])].split('.')[-1]; oth = rn['2' if truth[r['point_id']] == 1 else '1'].split('.')[-1]
        gold_names = {gl['server_position']: srv, OPP[gl['server_position']]: oth}
        ev_ok = {k: r['v3_pred'][k] == gl[g2] for k, g2 in (('server', 'server_position'), ('point_winner', 'point_winner'), ('finish_type', 'finish_type'))}
        for m, gen in r['generations'].items():
            a = auto_checks(gen['text'], r['events']); mr = manual.get(f"{r['point_id']}|{m}", {})
            rows.append({'point_id': r['point_id'], 'method': m, 'v3_events': json.dumps(r['v3_pred'], ensure_ascii=False),
                         'e1_mapping': json.dumps(r['e1_mapping'], ensure_ascii=False) if r['e1_mapping'] else '판단불가(' + ';'.join(r['e1_undecided']) + ')',
                         'commentary_named': gen['named_text'], 'commentary_positions': gen['text'],
                         'invented_shot_words': ','.join(a['invented_shot_words']), 'finish_word_present': a['finish_word_present'], 'repetition_flag': a['repetition_flag'],
                         'consistent_with_input(manual)': mr.get('consistent'), 'invented(manual)': mr.get('invented'), 'unnatural(manual)': mr.get('unnatural'), 'note(manual)': mr.get('note'),
                         'gold': json.dumps({'server': gl['server_position'], 'point_winner': gl['point_winner'], 'finish_type': gl['finish_type']}, ensure_ascii=False),
                         'v3_correct': json.dumps(ev_ok, ensure_ascii=False), 'names_correct': (r['e1_mapping'] is not None and r['speech_names'] == gold_names) if r['e1_mapping'] else None,
                         'failure_stage': mr.get('failure_stage')})
    with open(RES / 'e2_table.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    {'select': select, 'generate': generate, 'evaluate': evaluate}[sys.argv[1]]()
