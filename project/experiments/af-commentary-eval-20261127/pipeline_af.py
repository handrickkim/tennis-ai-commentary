"""AF 122 최종 자동 해설 평가 파이프라인 — 단계별 실행, 모든 단계는 freeze_af.json 해시 확인 후 실행. 출력은 있으면 덮어쓰지 않음.

  check    : 준비 확인만(모델·영상 판독 없음)
  scan     : AF 세트 영상 3개 → sbz3.scan 의 t·present·dot_row 만 저장(CPU). 숫자 판독 결과는 쓰지 않음
  conf     : v3 ZA fold 어댑터로 AF 122 서브 위치 확률(교사 강제, 생성 없음, GPU) — E1 v3_server_conf.py 와 같은 방식
  names    : E1 serve_name.serve_row·map_names(수정 없이 import) → 이름 매핑 또는 판단불가(사유 기록)
  inputs   : v3 ZA fold 저장 자유 생성 예측(server·point_winner·finish_type) + 이름 → A/B/C/D 공통 입력(판단불가 → '위쪽 선수'/'아래쪽 선수')
  generate : A 규칙(phrase_bank.rule_template) · B Base+few-shot · C QLoRA v2 Seed 42 → D = factcheck.decide(C) (GPU)
  score    : 자동 지표 + 정답 비교 + 블라인드 표
고정 결정(사용자 2026-11-27): 영상 이벤트 = v3 ZA fold 단일 체크포인트(자유 생성, E2·ZA 파이프라인과 같음), 5-fold 다수결 없음.
이름 정답 = name_truth/visual_truth.json(30 표본, 자동 매핑 전 육안 기록). 자동 매핑 결과를 정답으로 쓰지 않음. AF 에서 표시등 판독이 실패해도 규칙 수정 없음.
"""
from __future__ import annotations
import csv, hashlib, json, random, sys, tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent; EXP = HERE.parent; PROJ = EXP.parent
AF = EXP / 'af-independent-eval-20261125'; CQ = EXP / 'commentary-qlora-v2-prep-20261127'; E1 = EXP / 'serve-name-20261127'; SBZ = EXP / 'scoreboard-winner-za-20261126'
V3_ADAPTER = EXP / 'mm-retrain-prep-20261124/runs/variable16/adapters/zverev_alcaraz_match_01'
V3_AF_RUN = AF / 'eval-20261126/runs/v3_zverev_alcaraz_match_01.jsonl'
AF_MAN = AF / 'eval-20261126/frame_manifest_af.json'
LABELS = AF / 'labels/frozen/labels_af-20261126-052014.csv'
OUT = HERE / 'outputs'; RES = HERE / 'results'
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}
for p in (CQ, CQ / 'factcheck', E1, EXP / 'finetune-20261121-d9de859ba5', PROJ / 'semiauto-commentary', EXP / 'multimodal-events-20261122-v2', EXP / 'multimodal-smoke-20261122-1160ee81'):
    sys.path.insert(0, str(p))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
speech = lambda n: n.split('.')[-1]


def verify():
    fz = json.loads((HERE / 'freeze_af.json').read_text())
    bad = [f for f, h in fz['sha256'].items() if sha(Path(f) if f.startswith('/') else HERE / f) != h]
    if bad: raise SystemExit(f'고정 해시 불일치: {bad}')
    return fz


def points():
    from af_label_store import AFLabelStore
    fr = json.loads((AF / 'labels/freeze-20261126-052014.json').read_text())
    with tempfile.TemporaryDirectory() as t:   # 라벨 CSV 미사용
        st = AFLabelStore(AF, labels_path=Path(t) / 'none.csv', state_dir=Path(t), segments_path=AF / fr['segments_af_json']['path'], points_file=AF / fr['base_points']['path'])
        P = {p: dict(st.points[p]) for p in st.order}
    return fr['eval_point_ids'], P


def v3_preds():
    from train_events import parse
    out = {}
    for x in rd(V3_AF_RUN):
        _, p = parse(x['free']); out[x['point_id']] = {k: (p or {}).get(k) for k in ('server', 'point_winner', 'finish_type')}
    return out


def guard(p):
    if Path(p).exists(): raise FileExistsError(p)
    Path(p).parent.mkdir(parents=True, exist_ok=True)


def check():
    fz = verify(); ids, P = points(); cfg = json.loads((HERE / 'config/af_match.json').read_text()); man = json.loads(AF_MAN.read_text())['clips']
    run_meta = json.loads((AF / 'eval-20261126/runs/v3_zverev_alcaraz_match_01_meta.json').read_text()); v3 = v3_preds()
    rep = {'freeze_ok': True, 'eval_ids': len(ids), 'ids_with_segment': sum(i in P for i in ids), 'per_set': dict(Counter(P[i]['set_key'] for i in ids)),
           'videos_exist': {s: Path(v).exists() for s, v in cfg['videos'].items()},
           'v3_adapter_sha_matches_af_run_meta': sha(V3_ADAPTER / 'adapter_model.safetensors') == run_meta['spec']['adapter_sha256'],
           'v3_af_run_sha_matches_meta': sha(V3_AF_RUN) == run_meta['output_sha256'], 'v3_af_run_repro_ok': all(r['equal'] for r in run_meta['repro']),
           'v3_preds': len(v3), 'v3_preds_valid_all3': sum(all(v.get(k) for k in ('server', 'point_winner', 'finish_type')) for v in v3.values()),
           'frames_for_all_ids': all(i in man and all(Path(f['file']).exists() for f in man[i]['frames']) for i in ids),
           'name_truth_sample': len(json.loads((HERE / 'name_truth/sample.json').read_text())['point_ids']),
           'visual_truth_points': len(json.loads((HERE / 'name_truth/visual_truth.json').read_text())['points']),
           'outputs_absent': not OUT.exists() or not any(OUT.iterdir()), 'labels_sha_matches_af_freeze': sha(LABELS) == json.loads((AF / 'labels/freeze-20261126-052014.json').read_text())['labels_csv']['sha256']}
    # CPU 확인: AF 클립 하나를 v3 와 같은 방식으로 인코딩(모델 없음)
    sys.path.insert(0, str(EXP / 'mm-retrain-prep-20261124')); import train_v3 as tv
    tv.setup('variable16'); proc = tv.c3.ft.load_processor(); b, info = tv.c3.encode(proc, man[ids[0]]); rep['encode_one_clip'] = {'id': ids[0], **info}
    # 이름 매핑·점검기 함수 동작 확인(합성 입력, AF 판독 없음)
    import serve_name as SN, factcheck as FC, phrase_bank as PB
    rep['map_names_selftest'] = SN.map_names(1, cfg['row_names'], '위쪽', 0.99, True)[0] == {'위쪽': 'T.프리츠', '아래쪽': 'C.알카라스'}
    inp = {'server': '프리츠', 'point_winner': '알카라스', 'finish_type': '위너'}; t_a = PB.rule_template(inp)[0]
    rep['factcheck_selftest'] = FC.check(t_a, inp, ['프리츠', '알카라스'])['verdict'] == 'pass' and FC.check(t_a.replace('알카라스', '알카라츠'), inp, ['프리츠', '알카라스'])['verdict'] == 'error'
    RES.mkdir(exist_ok=True); (RES / 'readiness.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1) + '\n'); print(json.dumps(rep, ensure_ascii=False, indent=1))


def scan():
    verify(); import serve_name as SN, numpy as np
    cfg = json.loads((HERE / 'config/af_match.json').read_text())
    for s, v in cfg['videos'].items():
        f = OUT / f'dots_{s}.npz'; guard(f); np.savez_compressed(f, **SN.dot_timeline(v)); print(s, sha(f))


def conf():
    verify(); out = OUT / 'v3_conf_af.jsonl'; guard(out)
    import torch
    from peft import PeftModel
    sys.path.insert(0, str(EXP / 'mm-retrain-prep-20261124')); import train_v3 as tv
    tv.setup('variable16'); c3 = tv.c3; ids, _ = points(); man = json.loads(AF_MAN.read_text())['clips']; v3 = v3_preds()
    processor = c3.ft.load_processor(); tok = processor.tokenizer
    model = PeftModel.from_pretrained(c3.ft.load_base(training=False), V3_ADAPTER); model.eval(); recs = []
    for pid in ids:
        b, _ = c3.encode(processor, man[pid]); lp = {}
        for side, txt in {'위쪽': '{"server":"위쪽","', '아래쪽': '{"server":"아래쪽","'}.items():
            suf = tok(txt, add_special_tokens=False, return_tensors='pt')['input_ids']
            bb = dict(b); bb['input_ids'] = torch.cat((b['input_ids'], suf), 1); bb['attention_mask'] = torch.ones_like(bb['input_ids'])
            if 'mm_token_type_ids' in b: m = b['mm_token_type_ids']; bb['mm_token_type_ids'] = torch.cat((m, torch.zeros_like(suf, dtype=m.dtype)), 1)
            bb = {k: v.to(0) for k, v in bb.items()}
            with torch.inference_mode(): logits = model(**bb).logits[0].float()
            n = suf.shape[1]; L = bb['input_ids'].shape[1]
            lp[side] = float(torch.log_softmax(logits[L - n - 1:L - 1], -1).gather(1, bb['input_ids'][0, L - n:].unsqueeze(1)).sum())
        p_up = float(torch.sigmoid(torch.tensor(lp['위쪽'] - lp['아래쪽']))); top = '위쪽' if p_up >= 0.5 else '아래쪽'
        recs.append({'point_id': pid, 'logp': lp, 'p_위쪽': round(p_up, 6), 'argmax': top, 'p_max': round(max(p_up, 1 - p_up), 6), 'saved_pred': v3[pid]['server'], 'reproduced': top == v3[pid]['server']})
        print(pid, top, recs[-1]['p_max'], recs[-1]['reproduced'], flush=True)
    out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in recs))


def names():
    verify(); out = OUT / 'names_af.json'; guard(out)
    import serve_name as SN, numpy as np
    cfg = json.loads((HERE / 'config/af_match.json').read_text()); ids, P = points()
    TL = {s: dict(np.load(OUT / f'dots_{s}.npz')) for s in cfg['videos']}; C = {r['point_id']: r for r in rd(OUT / 'v3_conf_af.jsonl')}; recs = []
    for pid in ids:
        a = P[pid]['start_seconds']; c = C[pid]; row, rwhy, n = SN.serve_row(TL[P[pid]['set_key']], a)
        mp, why = SN.map_names(row, cfg['row_names'], c['saved_pred'], c['p_max'], c['reproduced'])
        recs.append({'point_id': pid, 'set': P[pid]['set_key'], 'start': a, 'dot_counts': n, 'serve_row': row, 'serve_row_issue': rwhy, 'v3_server': c['saved_pred'],
                     'v3_p_max': c['p_max'], 'mapping': mp, 'undecided_reasons': why})
    out.write_text(json.dumps({'rules': 'E1 serve_name.serve_row/map_names 그대로(WIN −1~+2초, 3표본, p_max ≥ 0.90)', 'points': recs}, ensure_ascii=False, indent=1) + '\n')
    print('mapped', sum(r['mapping'] is not None for r in recs), '/', len(recs))


def inputs():
    verify(); out = OUT / 'inputs_af.jsonl'; guard(out)
    import phrase_bank as PB
    v3 = v3_preds(); N = {r['point_id']: r for r in json.loads((OUT / 'names_af.json').read_text())['points']}; rows = []
    for pid, r in N.items():
        e = v3[pid]; mp = r['mapping'] or {s: f'{s} 선수' for s in OPP}; mp = {k: speech(v) for k, v in mp.items()}
        ok = e['server'] in OPP and e['point_winner'] in OPP and bool(e['finish_type'])
        inp = {'server': mp[e['server']], 'point_winner': mp[e['point_winner']], 'finish_type': e['finish_type']} if ok else None
        players = sorted(set(mp.values()))
        rows.append({'example_id': pid, 'v3_events': e, 'name_mapping': r['mapping'], 'name_undecided': r['undecided_reasons'], 'input': inp, 'players': players,
                     'consistent_combo': bool(inp) and PB.consistent(inp['finish_type'], inp['server'] == inp['point_winner'])})
    out.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows)); print(len(rows), sum(x['input'] is not None for x in rows))


def generate():
    verify(); out = OUT / 'generations_af.jsonl'; guard(out)
    import common as C, phrase_bank as PB, factcheck as FC, train_v2 as TV
    from peft import PeftModel
    cfg = json.loads((CQ / 'train_config_v2.json').read_text()); ins = cfg['instruction']; mx = cfg['generation']['max_new_tokens']
    shots = [(f['input'], f['target']) for f in rd(CQ / 'data/fewshot.jsonl')]
    processor = C.load_processor(); model = PeftModel.from_pretrained(C.load_base(training=False), CQ / 'runs/v2/adapters/v2_za_set2_holdout/full'); model.eval(); rows = []
    for x in rd(OUT / 'inputs_af.jsonl'):
        inp = x['input']
        if inp is None:
            for m in ('A_template', 'B_base_fewshot', 'C_qlora_v2', 'D_qlora_check_A'): rows.append({'example_id': x['example_id'], 'method': m, 'text': None, 'note': 'v3 예측 무효'})
            continue
        rows.append({'example_id': x['example_id'], 'method': 'A_template', 'text': PB.rule_template(inp)[0], 'eos': True})
        for m, fs, use in (('B_base_fewshot', shots, False), ('C_qlora_v2', (), True)):
            b, _ = C.encode_prompt(processor, TV.messages_v2(inp, ins, fs)); b = {k: v.to(0) for k, v in b.items()}
            if use: text, st = C.generate(model, processor, b, max_new_tokens=mx)
            else:
                with model.disable_adapter(): text, st = C.generate(model, processor, b, max_new_tokens=mx)
            rows.append({'example_id': x['example_id'], 'method': m, 'text': text, 'eos': st['ended_with_eos']})
        dt, src, chk = FC.decide(inp, x['players'], rows[-1]['text'])
        rows.append({'example_id': x['example_id'], 'method': 'D_qlora_check_A', 'text': dt, 'eos': True, 'source': src, 'check': chk})
        print(x['example_id'], '|', ' || '.join(r['text'] for r in rows[-4:]), flush=True)
    out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)); (OUT / 'generations_af.sha256').write_text(sha(out) + '\n')


def score():
    verify(); g = OUT / 'generations_af.jsonl'; assert sha(g) == (OUT / 'generations_af.sha256').read_text().strip()
    import eval_metrics as EM, factcheck as FC
    G = {r['point_id']: r for r in csv.DictReader(open(LABELS, encoding='utf-8-sig'))}
    X = {x['example_id']: x for x in rd(OUT / 'inputs_af.jsonl')}; R = rd(g); NT = json.loads((HERE / 'name_truth/visual_truth.json').read_text())['points']
    S = {}
    # 이름 매핑
    mapped = [x for x in X.values() if x['name_mapping']]
    samp = []
    for pid, t in NT.items():
        m = X[pid]['name_mapping']; gs = G[pid]['server']; truth = {gs: t['server_name'], OPP[gs]: next(n for n in ('T.프리츠', 'C.알카라스') if n != t['server_name'])}
        samp.append({'id': pid, 'mapped': m is not None, 'correct': m == truth if m else None})
    S['name_mapping'] = {'n': len(X), 'mapped': len(mapped), 'undecided': len(X) - len(mapped), 'undecided_rate': round(1 - len(mapped) / len(X), 4),
                         'undecided_reasons': dict(Counter(';'.join(x['name_undecided']) for x in X.values() if not x['name_mapping'])),
                         'visual_sample_30': {'n': 30, 'mapped': sum(s['mapped'] for s in samp), 'correct': sum(bool(s['correct']) for s in samp),
                                              'wrong': [s['id'] for s in samp if s['correct'] is False], 'note': '30 표본 결과 — 122 전체 정확도가 아님'}}
    # 영상 이벤트 3항목(위치 기준, 기존 정답)
    ev = [(X[i]['v3_events'], G[i]) for i in X]
    S['v3_events'] = {'server': sum(e['server'] == g['server'] for e, g in ev), 'point_winner': sum(e['point_winner'] == g['point_winner'] for e, g in ev),
                      'finish_type': sum(e['finish_type'] == g['finish_type'] for e, g in ev), 'all3': sum(e['server'] == g['server'] and e['point_winner'] == g['point_winner'] and e['finish_type'] == g['finish_type'] for e, g in ev),
                      'finish_confusion(gold→pred)': dict(Counter(f"{g['finish_type']}→{e['finish_type']}" for e, g in ev if e['finish_type'] != g['finish_type']))}
    # 해설
    for m in ('A_template', 'B_base_fewshot', 'C_qlora_v2', 'D_qlora_check_A'):
        rr = [r for r in R if r['method'] == m and r['text'] is not None]; d = {}
        d['vs_input'] = EM.aggregate([{'text': r['text'], 'input': X[r['example_id']]['input'], 'eos': r.get('eos', True)} for r in rr])
        d['checker_on_output'] = dict(Counter(FC.check(r['text'], X[r['example_id']]['input'], X[r['example_id']]['players'])['verdict'] for r in rr)) if m != 'D_qlora_check_A' else None
        # 실제 경기 기준(이름 제외, 122): 입력 충실 ∧ v3 종료 방식 정답 ∧ '서버 득점 여부' 정답
        role = []
        for r in rr:
            x = X[r['example_id']]; g = G[r['example_id']]; s1 = EM.score_one(r['text'], x['input'], r.get('eos', True))
            ok_in = s1['winner_ok'] and s1['finish_ok'] and s1['server_ok']
            role.append(ok_in and x['v3_events']['finish_type'] == g['finish_type'] and (x['v3_events']['point_winner'] == x['v3_events']['server']) == (g['point_winner'] == g['server']))
        d['end_to_end_role_122'] = {'correct': sum(role), 'n': len(rr)}
        # 실제 경기 기준(이름 포함, 30 표본): 정답 이벤트 + 육안 이름
        nm = []
        for r in rr:
            if r['example_id'] not in NT: continue
            g = G[r['example_id']]; t = NT[r['example_id']]; srv = speech(t['server_name']); oth = '알카라스' if srv == '프리츠' else '프리츠'
            gi = {'server': srv, 'point_winner': srv if g['point_winner'] == g['server'] else oth, 'finish_type': g['finish_type']}
            s2 = EM.score_one(r['text'], gi, r.get('eos', True)); nm.append(s2['winner_ok'] and s2['finish_ok'] and s2['server_ok'] and not s2['hallucination'])
        d['end_to_end_named_sample30'] = {'correct': sum(nm), 'n': len(nm), 'note': '30 표본 — 122 전체가 아님'}
        d['by_gold_finish_end_to_end_role'] = {f: f"{sum(o for o, r in zip(role, rr) if G[r['example_id']]['finish_type'] == f)}/{sum(G[r['example_id']]['finish_type'] == f for r in rr)}" for f in sorted({g['finish_type'] for g in G.values()})}
        if m == 'D_qlora_check_A': d['sources'] = dict(Counter(r['source'] for r in rr))
        S[m] = d
    RES.mkdir(exist_ok=True); (RES / 'summary_af.json').write_text(json.dumps(S, ensure_ascii=False, indent=1) + '\n')
    items = [r for r in R if r['text'] is not None]; random.Random(42).shuffle(items)
    with open(RES / 'human_review_blind_af.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['item', 'example_id', 'input', 'text', 'fact_ok(1/0)', 'hallucination(1/0)', 'naturalness(1-5)', 'note'])
        for i, r in enumerate(items): w.writerow([i, r['example_id'], json.dumps(X[r['example_id']]['input'], ensure_ascii=False), r['text'], '', '', '', ''])
    (RES / 'human_review_key_af.json').write_text(json.dumps({i: r['method'] for i, r in enumerate(items)}, ensure_ascii=False) + '\n')
    print(json.dumps(S, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    {'check': check, 'scan': scan, 'conf': conf, 'names': names, 'inputs': inputs, 'generate': generate, 'score': score}[sys.argv[1]]()
